//! Physical execution for Delta table scans.
//!
//! This module implements [`DeltaScanExec`], the core execution plan that reads Parquet files
//! and applies Delta Lake protocol transformations to produce logical table data.

use std::collections::{HashSet, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::array::{RecordBatch, StringArray};
use arrow::compute::filter_record_batch;
use arrow::datatypes::{FieldRef, Schema, SchemaRef, UInt16Type};
use arrow_array::StringViewArray;
use arrow_array::{Array, ArrayRef, BooleanArray, UInt64Array};
use datafusion::common::config::ConfigOptions;
use datafusion::common::error::{DataFusionError, Result};
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{
    ColumnStatistics, Constraints, HashMap, exec_err, internal_datafusion_err, internal_err,
    plan_err,
};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::projection::{ProjectionMapping, ProjectionTargets};
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, LexOrdering, Partitioning, PhysicalSortExpr,
};
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::execution_plan::{CardinalityEffect, PlanProperties};
use datafusion::physical_plan::filter_pushdown::{FilterDescription, FilterPushdownPhase};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
    InputDistributionRequirements, PhysicalExpr, ReplaceChildrenOptions, SortOrderPushdownResult,
    Statistics, coalesce_partitions::CoalescePartitionsExec, stream::RecordBatchStreamAdapter,
    union::UnionExec,
};
use datafusion::scalar::ScalarValue;
use datafusion_datasource::{
    PartitionedFile, compute_all_files_statistics,
    file_scan_config::{FileScanConfig, FileScanConfigBuilder},
    source::DataSourceExec,
};
use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
use delta_kernel::schema::DataType as KernelDataType;
use delta_kernel::table_features::TableFeature;
use delta_kernel::{EvaluationHandler, ExpressionRef};
use deltalake_kernel_executor::query::scan::expr_adapter::DeltaPhysicalExprAdapterFactory;
use futures::TryStreamExt as _;
use futures::stream::{Stream, StreamExt};
use indexmap::IndexMap;
use object_store::path::Path as ObjectStorePath;

use super::OverlapPolicy;
use super::plan::KernelScanPlan;
use super::runtime_filter::RuntimeScanFilePruner;
use crate::delta_datafusion::file_id::file_id_field;
use crate::kernel::ARROW_HANDLER;
use crate::kernel::arrow::engine_ext::ExpressionEvaluatorExt;

const DELTA_MATERIALIZED_PUSHDOWN_SENTINEL: &str =
    "__delta_rs_unpushable_delta_materialized_filter";

/// Deletion-vector inputs for [`DeltaScanExec`].
#[derive(Clone, Debug)]
pub(super) enum DvExecutionState {
    NotPresent,
    Physical {
        /// DV masks and Parquet row counts by scan file ID.
        entries: Arc<HashMap<String, DeletionVectorEntry>>,
        /// Object store and metadata for each child file ID.
        physical_file_identities: Arc<super::PhysicalFileIdentityMap>,
    },
}

impl DvExecutionState {
    fn is_present(&self) -> bool {
        matches!(self, Self::Physical { .. })
    }

    fn entries(&self) -> Option<&Arc<HashMap<String, DeletionVectorEntry>>> {
        match self {
            Self::NotPresent => None,
            Self::Physical { entries, .. } => Some(entries),
        }
    }

    fn physical_file_identities(&self) -> Option<&super::PhysicalFileIdentityMap> {
        match self {
            Self::NotPresent => None,
            Self::Physical {
                physical_file_identities,
                ..
            } => Some(physical_file_identities),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct DeletionVectorEntry {
    pub keep_mask: Option<Vec<bool>>,
    /// None for files without a DV.
    pub row_count: Option<u64>,
}

/// Physical execution plan for scanning Delta tables.
///
/// Wraps a Parquet reader execution plan and applies Delta Lake protocol transformations
/// to produce the logical table data. This includes:
///
/// - **Column mapping**: Translates physical column names to logical names
/// - **Partition values**: Materializes partition column values from file paths
/// - **Deletion vectors**: Filters deleted rows by physical position
/// - **Schema evolution**: Handles missing columns and type coercion
///
/// # Data Flow
///
/// 1. Inner [`input`](Self::input) plan reads raw Parquet data
/// 2. Deletion vectors filter rows by physical position
/// 3. Per-file [`transforms`](Self::transforms) convert physical to logical schema
/// 4. Result is cast to the projected scan contract's result schema
#[derive(Clone, Debug)]
pub struct DeltaScanExec {
    scan_plan: Arc<KernelScanPlan>,
    /// Execution plan yielding the raw data read from data files.
    input: Arc<dyn ExecutionPlan>,
    /// Transforms to be applied to data eminating from individual files
    transforms: Arc<HashMap<String, ExpressionRef>>,
    /// The planner records deletion vector masks and physical file ownership here.
    dv_state: DvExecutionState,
    /// Public file paths keyed by compact scan file id.
    public_file_ids: Arc<super::PublicFileIdMap>,
    /// Execution metrics
    metrics: ExecutionPlanMetricsSet,
    /// File id column name carried by the input batches for per file correlation.
    input_file_id_column: String,
    /// User-visible file-id column name when projected in the output.
    file_id_column: Option<String>,
    /// plan properties
    properties: Arc<PlanProperties>,
    /// Aggregated partition column statistics
    partition_stats: HashMap<String, ColumnStatistics>,
    /// Selects the files to read when the scan starts, see [`super::RuntimeFileFilter`].
    file_pruner: Option<Arc<RuntimeScanFilePruner>>,
    /// Resolved per-file sort order over the parquet read schema, when the table
    /// declares one (`DeltaScanConfig::file_sort_order`).
    file_sort_order: Option<LexOrdering>,
    /// Result of a successful sort pushdown, or `None` without one. Valid only
    /// for the file grouping it was computed against.
    pushed: Option<Arc<PushedSort>>,
    /// Whether the table asserts that its files never overlap on the file sort
    /// order (`DeltaScanConfig::assume_no_overlap_on_sort`) or leaves that to
    /// be proven from their statistics.
    overlap: OverlapPolicy,
    /// Ordering over the logical output schema that this exec's execution
    /// partitions follow *by assumption*, set when the input's file groups were
    /// arranged under [`OverlapPolicy::Assume`] instead of being proven
    /// non-overlapping.
    ///
    /// DataFusion validates a file scan's declared ordering against per-group
    /// min/max statistics and drops it for any group of several files that
    /// cannot be proven sorted - which is exactly the case the assumption
    /// exists to cover - so this exec re-declares it.
    assumed_ordering: Option<LexOrdering>,
}

impl DisplayAs for DeltaScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        // TODO: actually implement formatting according to the type
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(f, "DeltaScanExec")?;
                if let Some(file_id_column) = &self.file_id_column {
                    write!(f, ": file_id_column={file_id_column}")?;
                }
                if let Some(row_index_field) = self.scan_plan.contract.retained_row_index_field() {
                    write!(f, ": row_index_column={}", row_index_field.name())?;
                }
                Ok(())
            }
        }
    }
}

/// Map a physical parquet column name used by the inner scan back to the
/// logical column name exposed by [`DeltaScanExec`].
fn input_to_logical_column_name(scan_plan: &KernelScanPlan, physical_name: &str) -> Option<String> {
    let table_config = scan_plan.table_configuration();
    if table_config.is_feature_enabled(&TableFeature::ColumnMapping) {
        let mode = table_config.column_mapping_mode();
        scan_plan.scan.logical_schema().fields().find_map(|field| {
            let physical = field.make_physical(mode).ok()?;
            (physical.name() == physical_name).then(|| field.name().to_string())
        })
    } else {
        Some(physical_name.to_string())
    }
}

/// Project the input's equivalence properties (orderings, constants, and
/// column/expression equivalences) into this exec's logical output schema.
///
/// The per-file kernel transforms (partition value injection, column mapping,
/// deletion vector filtering) preserve row order and the values of surviving
/// parquet columns, so any input column that maps unchanged in type into the
/// output schema carries its orderings, constants, and equivalences over.
fn project_input_equivalence_properties(
    scan_plan: &KernelScanPlan,
    input: &Arc<dyn ExecutionPlan>,
) -> EquivalenceProperties {
    let input_schema = input.schema();
    let output_schema = &scan_plan.contract.output_schema;
    let file_id_name = scan_plan.contract.file_id_field.name();
    let mapping: ProjectionMapping = input_schema
        .fields()
        .iter()
        .enumerate()
        .filter_map(|(input_idx, input_field)| {
            // The child's file-id column carries compact internal IDs, while the
            // output column of the same name and type holds public file paths, so
            // orderings, constants, and equalities on it do not carry across.
            if input_field.name() == file_id_name {
                return None;
            }
            let logical_name = input_to_logical_column_name(scan_plan, input_field.name())?;
            let output_idx = output_schema.index_of(&logical_name).ok()?;
            let output_field = output_schema.field(output_idx);
            if input_field.data_type() != output_field.data_type() {
                return None;
            }
            let source: Arc<dyn PhysicalExpr> =
                Arc::new(Column::new(input_field.name(), input_idx));
            let target: Arc<dyn PhysicalExpr> = Arc::new(Column::new(&logical_name, output_idx));
            Some((source, ProjectionTargets::from(vec![(target, output_idx)])))
        })
        .collect();
    let mut eq_properties = input
        .properties()
        .equivalence_properties()
        .project(&mapping, Arc::clone(output_schema));
    // `EquivalenceProperties::project` projects constraints assuming `mapping`
    // covers contiguous output indices `0..N`, which does not hold when Delta
    // injects partition or metadata columns into `output_schema`.
    eq_properties.set_constraints(Constraints::default());
    eq_properties
}

/// Rewrite an ordering over the input's physical columns as one over this
/// exec's logical output schema, truncating at the first sort column that does
/// not survive into the output. Returns `None` when nothing survives.
fn map_ordering_to_output(
    scan_plan: &KernelScanPlan,
    ordering: &LexOrdering,
) -> Option<LexOrdering> {
    let output_schema = &scan_plan.contract.output_schema;
    let mut mapped = Vec::new();
    for sort_expr in ordering.iter() {
        let Some(column) = sort_expr.expr.downcast_ref::<Column>() else {
            break;
        };
        let Some(logical_name) = input_to_logical_column_name(scan_plan, column.name()) else {
            break;
        };
        let Ok(index) = output_schema.index_of(&logical_name) else {
            break;
        };
        mapped.push(PhysicalSortExpr::new(
            Arc::new(Column::new(&logical_name, index)),
            sort_expr.options,
        ));
    }
    LexOrdering::new(mapped)
}

/// Whether `stat` describes a column holding exactly one non-null value:
/// a singleton in DataFusion's sense, with no nulls beside it.
fn is_single_valued(stat: &ColumnStatistics) -> bool {
    stat.null_count == Precision::Exact(0) && stat.is_singleton()
}

/// Descend through wrappers that hand their input's partitions on untouched -
/// same rows, same partition, same order - to whatever they wrap.
fn pass_through_leaf(plan: &Arc<dyn ExecutionPlan>) -> &Arc<dyn ExecutionPlan> {
    let mut plan = plan;
    while let Some(cooperative) = plan.downcast_ref::<CooperativeExec>() {
        plan = cooperative.input();
    }
    plan
}

/// A file's path and the byte range of it that a scan reads.
type FileExtent<'a> = (&'a ObjectStorePath, (u64, u64));

/// The ordered file extents of each of a parquet scan's file groups, or `None`
/// when the plan is not a single parquet scan (possibly behind pass-through
/// wrappers) whose grouping can be read.
fn file_group_extents(plan: &Arc<dyn ExecutionPlan>) -> Option<Vec<Vec<FileExtent<'_>>>> {
    let file_scan = pass_through_leaf(plan)
        .downcast_ref::<DataSourceExec>()?
        .data_source()
        .as_ref()
        .downcast_ref::<FileScanConfig>()?;
    Some(
        file_scan
            .file_groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|file| (&file.object_meta.location, file.range()))
                    .collect()
            })
            .collect(),
    )
}

/// Whether `new` reads exactly the file groups `old` did, in the same order.
///
/// Required for a [`PushedSort`] to remain compatible when the input changes:
/// it publishes statistics per execution partition, so the partitions have to
/// be the very ones it was computed against.
fn grouping_is_unchanged(old: &Arc<dyn ExecutionPlan>, new: &Arc<dyn ExecutionPlan>) -> bool {
    match (file_group_extents(old), file_group_extents(new)) {
        (Some(old), Some(new)) => old == new,
        _ => false,
    }
}

/// What a plan reads, flattened across its groups in partition order, with
/// pieces of one file that sit back to back merged into the range they cover
/// together.
///
/// This is the row sequence the plan hands on when its partitions are read in
/// index order, with the partition boundaries deliberately dropped: two plans
/// agreeing here read the same rows in the same order and differ only in
/// where they cut.
fn coalesced_extents(plan: &Arc<dyn ExecutionPlan>) -> Option<Vec<FileExtent<'_>>> {
    let mut merged: Vec<FileExtent<'_>> = Vec::new();
    for (path, (start, end)) in file_group_extents(plan)?.into_iter().flatten() {
        match merged.last_mut() {
            Some((last_path, (_, last_end))) if *last_path == path && *last_end == start => {
                *last_end = end;
            }
            _ => merged.push((path, (start, end))),
        }
    }
    Some(merged)
}

/// Whether `new` reads the same rows as `old` in the same order, independent
/// of how partitions are cut.
fn grouping_retains_row_order(old: &Arc<dyn ExecutionPlan>, new: &Arc<dyn ExecutionPlan>) -> bool {
    match (coalesced_extents(old), coalesced_extents(new)) {
        (Some(old), Some(new)) => old == new,
        _ => false,
    }
}

/// See through a round-robin repartition to the plan that actually reads files.
fn file_reading_input(input: &Arc<dyn ExecutionPlan>) -> Option<&Arc<dyn ExecutionPlan>> {
    match input.downcast_ref::<RepartitionExec>() {
        Some(repartition) => matches!(repartition.partitioning(), Partitioning::RoundRobinBatch(_))
            .then(|| repartition.input()),
        None => Some(input),
    }
}

/// Put byte-range pieces of the same file back together, keeping first-appearance
/// order. Returns `None` if any files are only partially read.
///
/// This is required to restore correct min/max stats and be able to prove files
/// are non-overlapping, because chunks from a split file inherit the min/max stats
/// of the full file.
///
/// Each file is represented by its first piece, borrowed as it came: nothing
/// is copied for a pushdown that is then refused, and the piece's range is
/// cleared when the file is materialized (see `plan_sort_pushdown`).
fn coalesce_file_ranges<'a>(pieces: &[&'a PartitionedFile]) -> Option<Vec<&'a PartitionedFile>> {
    let mut by_path: IndexMap<&ObjectStorePath, Vec<&'a PartitionedFile>> = IndexMap::new();
    for &piece in pieces {
        by_path
            .entry(&piece.object_meta.location)
            .or_default()
            .push(piece);
    }

    by_path
        .into_values()
        .map(|group| {
            let mut ranges: Vec<(u64, u64)> = group.iter().map(|piece| piece.range()).collect();
            ranges.sort_unstable();
            let mut covered = 0;
            for (start, end) in ranges {
                if start != covered {
                    return None;
                }
                covered = end;
            }
            (covered == group[0].object_meta.size).then_some(group[0])
        })
        .collect()
}

/// Result of a successful sort pushdown, which regroups files to achieve
/// an ordered output.
#[derive(Debug)]
struct PushedSort {
    /// `[partition prefix…, file sort order prefix…]`. The file groups are
    /// mutually non-overlapping and range-ordered on it.
    ordering: LexOrdering,
    /// Statistics for the ordering's leading partition columns, keyed by logical
    /// column name and indexed by execution partition.
    per_partition_stats: Vec<HashMap<String, ColumnStatistics>>,
}

/// Build [`PlanProperties`], projecting the input's equivalence properties
/// (orderings, constants, and column equivalences) into the logical output
/// schema and optionally advertising a pushed-down or assumed ordering ahead
/// of the orderings derived from the input.
fn plan_properties(
    scan_plan: &KernelScanPlan,
    input: &Arc<dyn ExecutionPlan>,
    pushed: Option<&PushedSort>,
    assumed_ordering: Option<&LexOrdering>,
) -> Arc<PlanProperties> {
    let mut eq_properties = project_input_equivalence_properties(scan_plan, input);
    if pushed.is_some() || assumed_ordering.is_some() {
        let projected_orderings: Vec<LexOrdering> =
            eq_properties.oeq_class().iter().cloned().collect();
        eq_properties.clear_orderings();
        if let Some(pushed) = pushed {
            eq_properties.add_ordering(pushed.ordering.clone());
        }
        if let Some(assumed) = assumed_ordering {
            eq_properties.add_ordering(assumed.clone());
        }
        eq_properties.add_orderings(projected_orderings);
    }
    Arc::new(PlanProperties::new(
        eq_properties,
        input.properties().partitioning.clone(),
        input.properties().emission_type,
        input.properties().boundedness,
    ))
}

impl DeltaScanExec {
    pub(super) fn new(
        scan_plan: Arc<KernelScanPlan>,
        input: Arc<dyn ExecutionPlan>,
        transforms: Arc<HashMap<String, ExpressionRef>>,
        dv_state: DvExecutionState,
        public_file_ids: Arc<super::PublicFileIdMap>,
        partition_stats: HashMap<String, ColumnStatistics>,
        metrics: ExecutionPlanMetricsSet,
    ) -> Self {
        let input_file_id_column = scan_plan.contract.file_id_field.name().to_owned();
        let file_id_column = scan_plan
            .contract
            .retain_file_id
            .then(|| scan_plan.contract.file_id_field.name().to_owned());
        let properties = plan_properties(&scan_plan, &input, None, None);
        Self {
            scan_plan,
            input,
            transforms,
            dv_state,
            public_file_ids,
            partition_stats,
            metrics,
            input_file_id_column,
            file_id_column,
            properties,
            file_pruner: None,
            file_sort_order: None,
            pushed: None,
            overlap: OverlapPolicy::Prove,
            assumed_ordering: None,
        }
    }

    /// Declare the resolved per-file sort order (over the parquet read schema).
    ///
    /// This is the table's full declaration, kept for
    /// [`Self::try_pushdown_sort`], which discards the current file grouping and
    /// builds its own. It is deliberately not narrowed the way
    /// [`Self::with_no_overlap_assumption`] narrows its argument.
    pub(super) fn with_file_sort_order(mut self, file_sort_order: Option<LexOrdering>) -> Self {
        self.file_sort_order = file_sort_order;
        self
    }

    /// Record the table's no-overlap assertion and the arrangement it produced.
    ///
    /// `overlap` is the table's declaration, which holds whatever became of the
    /// current file grouping: [`Self::try_pushdown_sort`] regroups from scratch
    /// and may use the assertion even when this grouping could not.
    ///
    /// `arrangement` is the ordering (over the parquet read schema) the input's
    /// file groups were *actually* arranged under - absent when the assertion
    /// could not be applied, and narrowed to the null-free prefix the groups
    /// really uphold. Declaring it is what recovers the ordering DataFusion
    /// drops.
    pub(super) fn with_no_overlap_assumption(
        mut self,
        overlap: OverlapPolicy,
        arrangement: Option<LexOrdering>,
    ) -> Self {
        self.overlap = overlap;
        self.assumed_ordering = arrangement
            .as_ref()
            .and_then(|ordering| map_ordering_to_output(&self.scan_plan, ordering));
        self.properties = plan_properties(
            &self.scan_plan,
            &self.input,
            self.pushed.as_deref(),
            self.assumed_ordering.as_ref(),
        );
        self
    }

    /// The ordering on which this exec's execution partitions are known to be
    /// mutually disjoint and arranged in range order other than through the
    /// statistics they publish, or `None` when no such claim is made.
    ///
    /// After a sort pushdown the regrouped file groups are disjoint and ordered
    /// on the pushed ordering by construction, under either overlap policy:
    /// group boundaries fall on partition-prefix key changes or on cuts within
    /// one already-ordered bucket. Without one, the claim is the table's
    /// assertion, when the file groups could be arranged on it.
    pub(crate) fn disjoint_ordering(&self) -> Option<&LexOrdering> {
        match &self.pushed {
            Some(pushed) => Some(&pushed.ordering),
            None => self.assumed_ordering.as_ref(),
        }
    }

    /// Read only the files that `pruner` keeps. The scan then executes its input when it is
    /// first polled, so that predicates set until then can skip files.
    pub(super) fn with_file_pruner(mut self, pruner: Option<Arc<RuntimeScanFilePruner>>) -> Self {
        self.file_pruner = pruner;
        self
    }

    // Keep the metrics: they hold the file counts recorded during planning.
    fn with_new_input_same_properties(&self, input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            input,
            ..Self::clone(self)
        }
    }

    fn with_new_input(&self, input: Arc<dyn ExecutionPlan>) -> Self {
        // The assumed arrangement rides on the order the rows come out in, not
        // on where the partition boundaries fall, so it survives a replacement
        // that re-cuts the same ordered stream.
        //
        // Withdrawing rather than failing, as the pushed sort does, because
        // this claim is advertised to rules that have not committed to it yet:
        // it is set at plan construction and DataFusion's optimizer rebuilds
        // the parquet scan underneath well before any sort is removed on its
        // strength. Failing there would refuse plans that are merely losing an
        // optimization.
        //
        // A pushed sort that got this far has already shown the grouping to
        // be unchanged (see `check_pushed_sort_grouping`), which retains the
        // row order too.
        let same_input = Arc::ptr_eq(&self.input, &input);
        let assumed_ordering = self.assumed_ordering.clone().filter(|_| {
            same_input || self.pushed.is_some() || grouping_retains_row_order(&self.input, &input)
        });
        Self {
            properties: plan_properties(
                &self.scan_plan,
                &input,
                self.pushed.as_deref(),
                assumed_ordering.as_ref(),
            ),
            input,
            assumed_ordering,
            ..Self::clone(self)
        }
    }

    /// Rebuild this exec around `input`, claiming `pushed` as the sort its
    /// file grouping serves and dropping any assumed arrangement, which
    /// described the previous input's file groups.
    fn with_input_and_pushed_sort(
        &self,
        input: Arc<dyn ExecutionPlan>,
        pushed: Option<Arc<PushedSort>>,
    ) -> Arc<dyn ExecutionPlan> {
        Arc::new(Self {
            properties: plan_properties(&self.scan_plan, &input, pushed.as_deref(), None),
            input,
            pushed,
            assumed_ordering: None,
            ..Self::clone(self)
        })
    }

    /// Check that a replacement input still reads the file grouping a pushed
    /// sort was computed against.
    fn check_pushed_sort_grouping(&self, input: &Arc<dyn ExecutionPlan>) -> Result<()> {
        if let Some(pushed) = &self.pushed
            && !Arc::ptr_eq(&self.input, input)
            && !grouping_is_unchanged(&self.input, input)
        {
            // The file grouping used for sort-pushdown is no longer valid, so the removal
            // of the `SortExec` may be unsafe and lead to out-of-order results.
            return internal_err!(
                "DeltaScanExec: the input was replaced by a plan whose file grouping \
                 does not match the regrouping made for the pushed-down sort `{}`; the \
                 sort above it has already been removed, so the ordering can no longer \
                 be guaranteed. Physical optimizer rules that run after `PushdownSort` \
                 must leave the parquet scan's file groups unchanged",
                pushed.ordering
            );
        }
        Ok(())
    }

    /// Offer an ordering this exec cannot serve itself to the scan underneath.
    ///
    /// The per-file work done here - partition values and column transforms -
    /// keeps rows in the order they arrive, so this node is transparent to
    /// ordering and the trait asks it to delegate and re-wrap. That reaches
    /// DataFusion's own file regrouping and its `Inexact` row-group
    /// reordering, which a reversed request can use to read the interesting
    /// end of each file first.
    ///
    /// This is not free. `PushdownSort` offers every `SortExec` to its input,
    /// and the parquet scan answers `Inexact` for any ordering that leads with
    /// a file column, rebuilding its `FileScanConfig` - a copy of every
    /// `PartitionedFile` - and ranking the files by statistics to do so. The
    /// reordering only pays off under a `LIMIT`, where the TopK sort above can
    /// finish early; a full sort gains nothing from it. The fetch is not
    /// visible here (the rule applies it to the answer), so the cost cannot be
    /// gated on it and is accepted as plan time proportional to the file count.
    fn delegate_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
    ) -> Result<SortOrderPushdownResult<Arc<dyn ExecutionPlan>>> {
        // A column this exec materialises is not the child's to order by, even
        // when the child has one of the same name: the child's file id column
        // holds compact ids rather than the paths this exec reports under it,
        // and they do not sort alike.
        if order
            .iter()
            .any(|sort_expr| self.references_delta_materialized_column(&sort_expr.expr))
        {
            return Ok(SortOrderPushdownResult::Unsupported);
        }
        // Nor can a column that does not survive the crossing into the child's
        // schema for any other reason be asked of it.
        let Some(child_order) = super::sort_pushdown::rebind_ordering(
            order,
            &self.scan_plan.contract.output_schema,
            &self.input.schema(),
        ) else {
            return Ok(SortOrderPushdownResult::Unsupported);
        };
        // Push down the sort to the child, rebuilding this exec's input with the re-ordered result.
        // Only relay `Exact` when the rebuilt exec's own properties satisfy `order`; otherwise
        // downgrade to `Inexact` so `PushdownSort` keeps the `SortExec` above us.
        match self.input.try_pushdown_sort(&child_order)? {
            SortOrderPushdownResult::Exact { inner } => {
                let rebuilt = self.with_input_and_pushed_sort(inner, None);
                if rebuilt
                    .properties()
                    .equivalence_properties()
                    .ordering_satisfy(order.iter().cloned())?
                {
                    Ok(SortOrderPushdownResult::Exact { inner: rebuilt })
                } else {
                    Ok(SortOrderPushdownResult::Inexact { inner: rebuilt })
                }
            }
            SortOrderPushdownResult::Inexact { inner } => Ok(SortOrderPushdownResult::Inexact {
                inner: self.with_input_and_pushed_sort(inner, None),
            }),
            SortOrderPushdownResult::Unsupported => Ok(SortOrderPushdownResult::Unsupported),
        }
    }

    fn has_deletion_vectors(&self) -> bool {
        self.dv_state.is_present()
    }

    fn validate_dv_child_topology(&self, input: &Arc<dyn ExecutionPlan>) -> Result<()> {
        if input.schema() != self.input.schema() {
            return plan_err!("DV child schema differs from the planned schema");
        }

        fn collect_sources(plan: &Arc<dyn ExecutionPlan>, sources: &mut HashSet<usize>) {
            if let Some(exec) = plan.downcast_ref::<DataSourceExec>()
                && let Some(config) = exec.data_source().downcast_ref::<FileScanConfig>()
            {
                sources.insert(Arc::as_ptr(&config.file_source) as *const () as usize);
            }
            for child in plan.children() {
                collect_sources(child, sources);
            }
        }

        fn scalar_file_id(value: &ScalarValue) -> Option<&str> {
            match value {
                ScalarValue::Dictionary(_, value) => scalar_file_id(value),
                ScalarValue::Utf8(Some(value)) | ScalarValue::LargeUtf8(Some(value)) => {
                    Some(value.as_str())
                }
                _ => None,
            }
        }

        fn visit(
            plan: &Arc<dyn ExecutionPlan>,
            expected: &super::PhysicalFileIdentityMap,
            sources: &HashSet<usize>,
            file_filter_id: Option<u64>,
            observed: &mut HashSet<String>,
        ) -> Result<()> {
            if let Some(fetch) = plan.fetch() {
                return plan_err!("DV child has fetch limit {fetch}");
            }
            if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>() {
                return visit(
                    coalesce.input(),
                    expected,
                    sources,
                    file_filter_id,
                    observed,
                );
            }
            if let Some(union) = plan.downcast_ref::<UnionExec>() {
                for input in union.inputs() {
                    visit(input, expected, sources, file_filter_id, observed)?;
                }
                return Ok(());
            }
            let Some(source_exec) = plan.downcast_ref::<DataSourceExec>() else {
                return plan_err!("DV child contains unsupported node {}", plan.name());
            };
            let Some(config) = source_exec.data_source().downcast_ref::<FileScanConfig>() else {
                return plan_err!("DV child must use FileScanConfig");
            };
            if !sources.contains(&(Arc::as_ptr(&config.file_source) as *const () as usize)) {
                return plan_err!("DV child changed Parquet source");
            }
            if !matches!(
                config.output_partitioning,
                Some(datafusion::physical_expr::Partitioning::UnknownPartitioning(partitions))
                    if partitions == config.file_groups.len()
            ) {
                return plan_err!("DV child has invalid file group partitioning");
            }
            // The only allowed filter is the file filter of the runtime file pruner. It skips
            // whole files, so the rows of a kept file stay aligned with its deletion vector.
            if let Some(filter) = config.file_source.filter()
                && (file_filter_id.is_none() || filter.expression_id() != file_filter_id)
            {
                return plan_err!(
                    "DeltaScanExec rejects file source filters during sequential deletion vector scans"
                );
            }

            for group in &config.file_groups {
                for file in group.iter() {
                    let Some(file_id) = file.partition_values.first().and_then(scalar_file_id)
                    else {
                        return plan_err!("DV child file has no scan file ID");
                    };
                    if file.range.is_some() {
                        return plan_err!("DV child file '{file_id}' uses a byte range");
                    }
                    let Some(expected_file) = expected.get(file_id) else {
                        return plan_err!("DV child has unknown file ID '{file_id}'");
                    };
                    if expected_file.object_store_url != config.object_store_url
                        || expected_file.object_meta != file.object_meta
                    {
                        return plan_err!(
                            "DV child file '{file_id}' changed store or object metadata"
                        );
                    }
                    if !observed.insert(file_id.to_owned()) {
                        return plan_err!("DV child repeats file ID '{file_id}'");
                    }
                }
            }
            Ok(())
        }

        let expected = self.dv_state.physical_file_identities().ok_or_else(|| {
            internal_datafusion_err!("DV child validation requires physical state")
        })?;
        let file_filter_id = self
            .file_pruner
            .as_ref()
            .and_then(|pruner| pruner.predicate().expression_id());
        let mut observed = HashSet::new();
        let mut sources = HashSet::new();
        collect_sources(&self.input, &mut sources);
        visit(input, expected, &sources, file_filter_id, &mut observed)?;
        if observed.len() != expected.len() {
            return plan_err!("DV child omits selected files");
        }
        Ok(())
    }

    /// Transform the statistics from the inner physical parquet read plan to the logical
    /// schema we expose via the table provider. We do not attempt to provide meaningful
    /// statistics for metadata columns as we do not expect these to be useful in planning.
    /// - predicates on metadata columns (like file id) are not really useful (random etc.)
    fn map_statistics(
        &self,
        mut stats: Statistics,
        partition: Option<usize>,
    ) -> Result<Statistics> {
        // Column statistics include stats for the added file id column, so we expect the
        // number of physical schema fields + 1 to match the number of column statistics.
        // We validate this to en sure we can safely remap the statistics below.
        if self.scan_plan.scan.physical_schema().fields().len() > stats.column_statistics.len() {
            return internal_err!(
                "mismatched number of column statistics: expected {}, got {}",
                self.scan_plan.scan.physical_schema().fields().len(),
                stats.column_statistics.len()
            );
        }

        let config = self.scan_plan.table_configuration();
        let mut new_stats = Vec::with_capacity(self.schema().fields().len());

        // After a sort pushdown, prefer the exact per-execution-partition
        // partition-column statistics computed while regrouping the files.
        let per_partition = partition
            .zip(self.pushed.as_ref())
            .and_then(|(idx, pushed)| pushed.per_partition_stats.get(idx));
        // The aggregated stats span every scanned file: valid bounds for a
        // single execution partition, but exact only when there is just one -
        // or when the column holds a single value, so that no partition can
        // differ from the whole.
        let aggregate_is_exact =
            partition.is_none() || self.properties.partitioning.partition_count() == 1;
        let partition_stat = |name: &str| -> Option<ColumnStatistics> {
            if let Some(stat) = per_partition.and_then(|map| map.get(name)) {
                return Some(stat.clone());
            }
            let stat = self.partition_stats.get(name).cloned()?;
            Some(if aggregate_is_exact || is_single_valued(&stat) {
                stat
            } else {
                stat.to_inexact()
            })
        };

        if config.is_feature_enabled(&TableFeature::ColumnMapping) {
            let get_index = |name| {
                if let Some(logical) = self.scan_plan.scan.logical_schema().field(name) {
                    let physical = logical.make_physical(config.column_mapping_mode()).ok()?;
                    self.input.schema().index_of(physical.name()).ok()
                } else {
                    None
                }
            };

            for field in self.schema().fields() {
                if let Some(index) = get_index(field.name()) {
                    new_stats.push(stats.column_statistics[index].clone());
                } else if let Some(part_stat) = partition_stat(field.name()) {
                    new_stats.push(part_stat);
                } else {
                    new_stats.push(Default::default());
                }
            }
        } else {
            for field in self.schema().fields() {
                if let Some((index, _)) = self
                    .scan_plan
                    .scan
                    .physical_schema()
                    .field_with_index(field.name())
                {
                    new_stats.push(stats.column_statistics[index].clone());
                } else if let Some(part_stat) = partition_stat(field.name()) {
                    new_stats.push(part_stat);
                } else {
                    new_stats.push(Default::default());
                }
            }
        }

        stats.column_statistics = new_stats;
        if self.has_deletion_vectors() {
            // Child statistics describe physical Parquet rows. This node reports conservative
            // bounds unless the DV index contains numRecords.
            stats = stats.to_inexact();
        }
        Ok(stats)
    }

    /// The default physical expr adapter rewrites missing nullable columns to null literals.
    /// That rewrite supports schema evolution. Delta materialized columns live above the
    /// Parquet child, including partition values, file id, and row index. Dynamic filters
    /// on those columns must stay bound to this exec's output schema; rewriting them
    /// against the Parquet child can turn them into null literals and drop rows.
    fn references_delta_materialized_column(&self, filter: &Arc<dyn PhysicalExpr>) -> bool {
        let input_schema = self.input.schema();
        collect_columns(filter).iter().any(|column| {
            if self.file_id_column.as_deref() == Some(column.name()) {
                return true;
            }
            if self
                .scan_plan
                .contract
                .retained_row_index_field()
                .as_ref()
                .is_some_and(|field| field.name() == column.name())
            {
                return true;
            }
            self.scan_plan
                .contract
                .result_schema
                .field_with_name(column.name())
                .is_ok()
                && input_schema.field_with_name(column.name()).is_err()
        })
    }
}

impl ExecutionPlan for DeltaScanExec {
    fn name(&self) -> &'static str {
        "DeltaScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        if self.scan_plan.contract.retained_row_index_field().is_some()
            || self.has_deletion_vectors()
        {
            // DeltaScanExec requires one stream to preserve physical row order for retained row
            // indexes. DV scans also use one stream.
            InputDistributionRequirements::new(vec![Distribution::SinglePartition])
        } else {
            InputDistributionRequirements::new(vec![Distribution::UnspecifiedDistribution])
        }
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // When this scan declares an output ordering, partitioning the input further
        // is not desirable as this loses exact statistics and ordering information,
        // which can prevent certain optimizations such as using a sort-preserving
        // merge or progressive evaluation to handle sorted reads.
        // Unordered scans keep the default behaviour and benefit from the added
        // parallelism of round-robin repartitioning.
        let has_ordering = !self
            .properties
            .equivalence_properties()
            .oeq_class()
            .is_empty();
        vec![!has_ordering]
    }

    // TODO: setting this will fail certain tests, but why
    // fn maintains_input_order(&self) -> Vec<bool> {
    //     vec![true]
    // }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return plan_err!("DeltaScan: wrong number of children {}", children.len());
        }
        let input = children.remove(0);
        if self.has_deletion_vectors() {
            self.validate_dv_child_topology(&input)?;
        }
        self.check_pushed_sort_grouping(&input)?;
        // An assumed arrangement has to be re-checked against any new input,
        // which keeping the properties would skip.
        let keep_assumed = self.assumed_ordering.is_none()
            || Arc::ptr_eq(&self.input, &input)
            || grouping_retains_row_order(&self.input, &input);
        match options.children_properties {
            ChildrenPropertiesMode::Keep if keep_assumed => {
                Ok(Arc::new(self.with_new_input_same_properties(input)))
            }
            ChildrenPropertiesMode::Keep | ChildrenPropertiesMode::Recompute => {
                Ok(Arc::new(self.with_new_input(input)))
            }
        }
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn repartitioned(
        &self,
        target_partitions: usize,
        config: &ConfigOptions,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if self.scan_plan.contract.retained_row_index_field().is_some()
            || self.has_deletion_vectors()
        {
            // A DeltaScanStream stores row ordinals for one execution partition.
            // DataFusion can split a file across streams after repartitioning.
            return Ok(None);
        }

        if self.pushed.is_some() {
            // The file groups were formed to be non-overlapping and range-ordered
            // for a pushed-down sort; re-splitting them would break that.
            return Ok(None);
        }

        if self.assumed_ordering.is_some() {
            // Repartitioning would interleave files and invalidate an
            // assumed order.
            //
            // Refusing here does not on its own keep the files whole:
            // DataFusion's optimizer still calls `repartitioned` on the
            // parquet scan directly, which this cannot intercept.
            // If that partitions files, `with_new_input` verifies whether
            // the assumed ordering is still valid.
            return Ok(None);
        }

        if let Some(input) = self.input.repartitioned(target_partitions, config)? {
            Ok(Some(Arc::new(self.with_new_input(input))))
        } else {
            Ok(None)
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // Normal planning enforces this through EnforceDistribution. Keep this check for
        // callers that build DeltaScanExec directly or replace its child plan.
        let retains_row_index = self.scan_plan.contract.retained_row_index_field().is_some();
        let has_deletion_vectors = self.has_deletion_vectors();
        if retains_row_index || has_deletion_vectors {
            let input_partition_count = self.input.properties().partitioning.partition_count();
            if input_partition_count > 1 {
                if retains_row_index {
                    return plan_err!(
                        "DeltaScanExec retained row indexes require a single input partition, got {input_partition_count}"
                    );
                }
                return plan_err!(
                    "DeltaScanExec sequential deletion vectors require a single input partition, got {input_partition_count}"
                );
            }
        }

        // Some inputs open all files as soon as they are executed. With a file pruner, execute
        // the input at the first poll, after the pruner has set the kept files in the input's
        // predicate.
        let input = match &self.file_pruner {
            Some(pruner) => {
                let pruner = Arc::clone(pruner);
                let input = Arc::clone(&self.input);
                let stream = futures::stream::once(async move {
                    pruner.start().await?;
                    input.execute(partition, context)
                })
                .try_flatten();
                Box::pin(RecordBatchStreamAdapter::new(self.input.schema(), stream))
            }
            None => self.input.execute(partition, context)?,
        };

        Ok(Box::pin(DeltaScanStream {
            scan_plan: Arc::clone(&self.scan_plan),
            kernel_type: Arc::clone(self.scan_plan.scan.logical_schema()).into(),
            input,
            baseline_metrics: BaselineMetrics::new(&self.metrics, partition),
            transforms: Arc::clone(&self.transforms),
            entries: self.dv_state.entries().cloned(),
            public_file_ids: Arc::clone(&self.public_file_ids),
            input_file_id_column: self.input_file_id_column.clone(),
            file_id_column: self.file_id_column.clone(),
            row_index_field: self.scan_plan.contract.retained_row_index_field(),
            row_index_by_file: HashMap::new(),
            pending: VecDeque::new(),
            schema_adapter: super::SchemaAdapter::new(Arc::clone(
                &self.scan_plan.contract.result_schema,
            )),
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn supports_limit_pushdown(&self) -> bool {
        !self.has_deletion_vectors() && self.input.supports_limit_pushdown()
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        if self.has_deletion_vectors() {
            CardinalityEffect::LowerEqual
        } else {
            CardinalityEffect::Equal
        }
    }

    fn fetch(&self) -> Option<usize> {
        if self.has_deletion_vectors() {
            None
        } else {
            self.input.fetch()
        }
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        if self.has_deletion_vectors() {
            return None;
        }
        let new_input = self.input.with_fetch(limit)?;
        // A child that took the fetch keeps its file groups; should one ever
        // not, refusing the fetch here leaves the limit above the scan.
        self.check_pushed_sort_grouping(&new_input).ok()?;
        Some(Arc::new(self.with_new_input_same_properties(new_input)))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        // We remap the child's column statistics onto the logical output schema in
        // `map_statistics`, so we need the child's statistics resolved.
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let stats = input_stats.first().ok_or_else(|| {
            internal_datafusion_err!("DeltaScanExec expects statistics for exactly one child")
        })?;
        self.map_statistics(Statistics::clone(stats), args.partition())
            .map(Arc::new)
    }

    /// Satisfy `ORDER BY <partition columns…>, <declared file sort order…>` by
    /// regrouping the underlying parquet files: bucket them by partition-column
    /// value, order each bucket on the file sort order, and concatenate the
    /// buckets in partition-column order. The resulting groups are mutually
    /// non-overlapping and range-ordered on the requested ordering, so the
    /// `SortExec` can be removed. See [`super::sort_pushdown`].
    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
    ) -> Result<SortOrderPushdownResult<Arc<dyn ExecutionPlan>>> {
        // Neither regrouping nor delegation can serve these tables.
        // Scans with deletion vectors or retained row indexes must read through
        // a single stream, so there is no regrouping to do, and a reordering
        // of the scan below is not worth the risk for them. Column mapping
        // renames columns between this exec's schema and the child's; neither
        // the file-sort-order columns nor the ordering handed down are
        // translated yet.
        if self.has_deletion_vectors()
            || self.scan_plan.contract.retained_row_index_field().is_some()
            || self
                .scan_plan
                .table_configuration()
                .is_feature_enabled(&TableFeature::ColumnMapping)
        {
            return Ok(SortOrderPushdownResult::Unsupported);
        }

        // Whatever this exec cannot serve by regrouping, the parquet scan below
        // may still be able to optimise for.
        let unsupported = || self.delegate_pushdown_sort(order);

        let Some(ordering) = LexOrdering::new(order.to_vec()) else {
            return unsupported();
        };

        // Check whether the requested ordering starts with partition columns
        // and can be handled by a regrouping.
        let Some(shape) = super::sort_pushdown::analyze_order(
            &ordering,
            &self.scan_plan.contract.output_schema,
            &self.scan_plan.parquet_read_schema,
            self.scan_plan
                .table_configuration()
                .metadata()
                .partition_columns(),
            self.file_sort_order.as_ref(),
        ) else {
            return unsupported();
        };

        // Only a single-store parquet scan is handled; multi-store unions and
        // any other wrapper are left alone.
        let Some(source) = file_reading_input(&self.input)
            .and_then(|input| input.downcast_ref::<DataSourceExec>())
        else {
            return unsupported();
        };
        let Some(file_scan) = source
            .data_source()
            .as_ref()
            .downcast_ref::<FileScanConfig>()
        else {
            return unsupported();
        };
        // A declared output partitioning describes the current file groups,
        // which the regrouping would invalidate.
        if file_scan.output_partitioning.is_some() {
            return unsupported();
        }

        let pieces: Vec<&PartitionedFile> = file_scan
            .file_groups
            .iter()
            .flat_map(|group| group.iter())
            .collect();
        // A byte-range piece stands in for its whole file until the files are
        // materialized: nothing in between reads the range.
        let files: Vec<&PartitionedFile> = if pieces.iter().any(|piece| piece.range.is_some()) {
            match coalesce_file_ranges(&pieces) {
                Some(files) => files,
                None => return unsupported(),
            }
        } else {
            pieces
        };
        let parquet_table_schema = file_scan
            .file_source()
            .table_schema()
            .table_schema()
            .clone();
        let target_groups = self.input.properties().partitioning.partition_count();

        // Try to form new groups ordered by the partition columns.
        // Try to avoid expensive metadata copying before this point.
        let Some(plan) = super::sort_pushdown::plan_sort_pushdown(
            &shape,
            &self.scan_plan.parquet_read_schema,
            &files,
            target_groups,
            self.overlap,
        )?
        else {
            return unsupported();
        };

        let table_width = parquet_table_schema.fields().len();
        let (file_groups, mut statistics) =
            compute_all_files_statistics(plan.file_groups, parquet_table_schema, true, false)?;
        // Per-file column stats are omitted when there's no predicate (#4522); the merged
        // stat then has an empty column vector. Rebuild it as all-unknown full width so the
        // file source sees the expected column count, as the original scan did.
        if statistics.column_statistics.is_empty() && table_width > 0 {
            statistics.column_statistics = vec![ColumnStatistics::new_unknown(); table_width];
        }
        // Rebuild the FileScanConfig field by field rather than through
        // `FileScanConfigBuilder::from(file_scan.clone())`: cloning the config
        // deep-copies every `PartitionedFile` only for `with_file_groups` to
        // drop them again. This code needs to be updated if a new field is added.
        let new_file_scan = FileScanConfigBuilder::new(
            file_scan.object_store_url.clone(),
            Arc::clone(file_scan.file_source()),
        )
        .with_limit(file_scan.limit)
        .with_constraints(file_scan.constraints.clone())
        .with_file_compression_type(file_scan.file_compression_type)
        .with_batch_size(file_scan.batch_size)
        .with_expr_adapter(file_scan.expr_adapter_factory.clone())
        .with_file_groups(file_groups)
        .with_statistics(statistics)
        // The original input may have carried a sort order, but the files
        // are now grouped so that they are ordered based on the partition columns.
        // The partition columns are not part of the input schema, so we don't
        // declare an ordering here.
        // Because no order is declared, the scan is not considered order-sensitive
        // by default, so we have to explicitly request the order to be preserved.
        //
        // Note: This comes with a trade-off as under some scenarios it's possible that
        // a sort is still required even after the sort pushdown, so some performance
        // might be lost by disabling work stealing and file range balancing.
        // That happens with `repartition_sorts` off: `CoalescePartitionsExec` delegates
        // the pushdown here, downgrades the `Exact` answer to `Inexact` because
        // its input had several partitions, and `PushdownSort` keeps the
        // `SortExec` over the regrouped scan.
        .with_preserve_order(true)
        .build();
        let new_input = DataSourceExec::from_data_source(new_file_scan) as Arc<dyn ExecutionPlan>;

        let pushed = Arc::new(PushedSort {
            ordering,
            per_partition_stats: plan.per_partition_stats,
        });
        Ok(SortOrderPushdownResult::Exact {
            // The regrouped input supersedes any no-overlap arrangement of the
            // original file groups; the pushed ordering describes it instead.
            inner: self.with_input_and_pushed_sort(new_input, Some(pushed)),
        })
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        if self.has_deletion_vectors() {
            return Ok(FilterDescription::all_unsupported(
                &parent_filters,
                &self.children(),
            ));
        }

        // Parent filters are bound against the logical output schema. For column mapped tables
        // the child parquet schema uses physical column names, so pushing the parent filter
        // through this exec again can rewrite it against the wrong child field. Provider level
        // predicate planning already handles the safe parquet pushdown path for these tables.
        if self
            .scan_plan
            .table_configuration()
            .is_feature_enabled(&TableFeature::ColumnMapping)
        {
            return Ok(FilterDescription::all_unsupported(
                &parent_filters,
                &self.children(),
            ));
        }

        let adapter_factory = DeltaPhysicalExprAdapterFactory;
        let adapted_filters = adapter_factory
            .create(
                Arc::clone(&self.scan_plan.contract.result_schema),
                self.input.schema(),
            )
            .and_then(|adapter| {
                parent_filters
                    .iter()
                    .map(|filter| {
                        if self.references_delta_materialized_column(filter) {
                            // DataFusion has no public API for mixed parent filter support.
                            // Pass an impossible child column to `from_children`; DataFusion
                            // reports this parent filter as unsupported.
                            Ok(Arc::new(Column::new(
                                DELTA_MATERIALIZED_PUSHDOWN_SENTINEL,
                                usize::MAX,
                            )) as Arc<dyn PhysicalExpr>)
                        } else {
                            adapter.rewrite(Arc::clone(filter))
                        }
                    })
                    .collect::<Result<Vec<_>>>()
            });

        match adapted_filters {
            Ok(filters) => FilterDescription::from_children(filters, &self.children()),
            Err(_) => Ok(FilterDescription::all_unsupported(
                &parent_filters,
                &self.children(),
            )),
        }
    }

    fn apply_expressions(
        &self,
        _expr_rewriter: &mut dyn FnMut(
            &Arc<dyn PhysicalExpr>,
        ) -> Result<TreeNodeRecursion, DataFusionError>,
    ) -> Result<TreeNodeRecursion, DataFusionError> {
        Ok(TreeNodeRecursion::Continue)
    }
}

/// Stream that produces logical RecordBatches from a Delta table scan.
///
/// Consumes raw Parquet data from the input stream and applies Delta Lake transformations
/// per-file to yield logical table data. Handles:
///
/// - Deletion vectors: Filters rows marked as deleted
/// - Column transforms: Applies partition value injection and column mapping
/// - Schema projection: Projects to requested columns only
/// - Type casting: Ensures output matches expected logical schema
///
/// Input batches may contain rows from multiple file IDs (e.g., due to upstream coalescing).
/// The stream splits such batches by contiguous file-id runs and applies per-file transforms.
struct DeltaScanStream {
    scan_plan: Arc<KernelScanPlan>,
    /// Kernel data type for the data after transformations
    kernel_type: KernelDataType,
    /// Input stream yielding raw data read from data files.
    input: SendableRecordBatchStream,
    /// Execution metrics
    baseline_metrics: BaselineMetrics,
    /// Transforms to be applied to data read from individual files
    transforms: Arc<HashMap<String, ExpressionRef>>,
    /// DV masks and Parquet row counts by scan file ID.
    entries: Option<Arc<HashMap<String, DeletionVectorEntry>>>,
    /// Public file paths keyed by compact scan file id.
    public_file_ids: Arc<super::PublicFileIdMap>,
    /// File id column name carried by the input batches for per file correlation.
    input_file_id_column: String,
    /// User-visible file-id column name when projected in the output.
    file_id_column: Option<String>,
    /// Row index field included in projected output.
    row_index_field: Option<FieldRef>,
    /// Per file ordinal state for this execution partition.
    ///
    /// `DataSourceExec` assigns whole `PartitionedFile`s to file groups. Each physical file has
    /// one scan stream partition owner.
    row_index_by_file: HashMap<String, u64>,
    pending: VecDeque<RecordBatch>,
    /// Cached schema adapter for efficient batch adaptation across batches
    schema_adapter: super::SchemaAdapter,
}

impl DeltaScanStream {
    fn batch_project(&mut self, batch: RecordBatch) -> Result<Vec<RecordBatch>> {
        // Clone the metric so the timer guard does not immutably borrow `self`,
        // which would conflict with the `&mut self` calls below.
        let elapsed = self.baseline_metrics.elapsed_compute().clone();
        let _timer = elapsed.timer();

        if batch.num_rows() == 0 {
            return Ok(vec![RecordBatch::new_empty(self.schema())]);
        }

        let file_id_idx = file_id_column_idx(&batch, &self.input_file_id_column)?;
        let file_runs = split_by_file_id_runs(&batch, file_id_idx)?;

        let mut results = Vec::with_capacity(file_runs.len());
        for (file_id, slice) in file_runs {
            results.push(self.batch_project_single_file(slice, file_id, file_id_idx)?);
        }
        Ok(results)
    }

    fn batch_project_single_file(
        &mut self,
        batch: RecordBatch,
        file_id: String,
        mut file_id_idx: usize,
    ) -> Result<RecordBatch> {
        let mut batch = if let Some(entries) = &self.entries {
            let entry = entries.get(&file_id).ok_or_else(|| {
                DataFusionError::Execution(format!("unknown compact file id '{file_id}'"))
            })?;
            let position_idx = batch.schema().index_of(super::PHYSICAL_POSITION_COLUMN)?;
            let mut filtered = if let Some(mask) = &entry.keep_mask {
                let positions = batch
                    .column(position_idx)
                    .as_any()
                    .downcast_ref::<arrow_array::Int64Array>()
                    .ok_or_else(|| {
                        DataFusionError::Execution("physical row position is not Int64".into())
                    })?;
                let selection = positions
                    .iter()
                    .map(|position| {
                        let position = position.ok_or_else(|| {
                            DataFusionError::Execution("null physical row position".into())
                        })?;
                        let position = u64::try_from(position).map_err(|_| {
                            DataFusionError::Execution("negative physical row position".into())
                        })?;
                        if entry.row_count.is_some_and(|count| position >= count) {
                            return exec_err!(
                                "physical row position {position} exceeds file bounds"
                            );
                        }
                        let index = usize::try_from(position).map_err(|_| {
                            DataFusionError::Execution(
                                "physical row position overflows usize".into(),
                            )
                        })?;
                        // Kernel omits trailing live rows from DV masks.
                        Ok(mask.get(index).copied().unwrap_or(true))
                    })
                    .collect::<Result<BooleanArray>>()?;
                filter_record_batch(&batch, &selection)?
            } else {
                batch
            };
            if position_idx < file_id_idx {
                file_id_idx -= 1;
            }
            filtered.remove_column(position_idx);
            filtered
        } else {
            batch
        };
        batch.remove_column(file_id_idx);

        let result = if let Some(transform) = self.transforms.get(&file_id) {
            let evaluator = ARROW_HANDLER
                .new_expression_evaluator(
                    self.scan_plan.scan.physical_schema().clone(),
                    transform.clone(),
                    self.kernel_type.clone(),
                )
                .map_err(|e| DataFusionError::External(Box::new(e)))?;

            evaluator
                .evaluate_arrow(batch)
                .map_err(|e| DataFusionError::External(Box::new(e)))?
        } else {
            batch
        };

        let result = if let Some(file_id_column) = &self.file_id_column {
            let public_file_id = super::public_file_id(&self.public_file_ids, &file_id)?;
            let file_id_field = file_id_field(Some(file_id_column));
            let file_id_col =
                super::file_id_array_for_value(&file_id_field, public_file_id, result.num_rows())?;
            super::finalize_transformed_batch(
                result,
                &self.scan_plan,
                Some((file_id_col, file_id_field)),
                &mut self.schema_adapter,
            )
        } else {
            super::finalize_transformed_batch(
                result,
                &self.scan_plan,
                None,
                &mut self.schema_adapter,
            )
        }?;

        self.append_row_index(result, &file_id)
    }

    fn append_row_index(&mut self, batch: RecordBatch, file_id: &str) -> Result<RecordBatch> {
        let Some(row_index_field) = self.row_index_field.clone() else {
            return Ok(batch);
        };

        let row_count = u64::try_from(batch.num_rows()).map_err(|_| {
            internal_datafusion_err!("batch row count does not fit u64 while assigning row indexes")
        })?;
        let next_row_index = self
            .row_index_by_file
            .entry(file_id.to_string())
            .or_default();
        let end = next_row_index.checked_add(row_count).ok_or_else(|| {
            internal_datafusion_err!(
                "row index overflow while assigning row indexes for file '{file_id}'"
            )
        })?;

        // MERGE keys surviving rows by one-based ordinal. DV positions are zero-based.
        let values = if row_count == 0 {
            Vec::new()
        } else {
            ((*next_row_index + 1)..=end).collect()
        };
        *next_row_index = end;

        let row_index: ArrayRef = Arc::new(UInt64Array::from(values));
        let mut columns = batch.columns().to_vec();
        columns.push(row_index);
        let mut fields = batch.schema().fields().to_vec();
        fields.push(row_index_field);

        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?)
    }
}

impl Stream for DeltaScanStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(batch) = self.pending.pop_front() {
            return self
                .baseline_metrics
                .record_poll(Poll::Ready(Some(Ok(batch))));
        }

        let poll = self.input.poll_next_unpin(cx).map(|x| match x {
            Some(Ok(batch)) => {
                let projected = match self.batch_project(batch) {
                    Ok(outputs) => {
                        let mut outputs = outputs.into_iter();
                        match outputs.next() {
                            Some(first) => {
                                self.pending.extend(outputs);
                                Ok(first)
                            }
                            None => {
                                Err(internal_datafusion_err!("batch_project returned no output"))
                            }
                        }
                    }
                    Err(err) => Err(err),
                };
                Some(projected)
            }
            other => other,
        });

        self.baseline_metrics.record_poll(poll)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let (low, _high) = self.input.size_hint();
        (self.pending.len() + low, None)
    }
}

impl RecordBatchStream for DeltaScanStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.scan_plan.contract.output_schema)
    }
}

#[inline]
fn file_id_column_idx(batch: &RecordBatch, file_id_column: &str) -> Result<usize> {
    batch
        .schema_ref()
        .fields()
        .iter()
        .position(|f| f.name() == file_id_column)
        .ok_or_else(|| {
            internal_datafusion_err!(
                "Expected column '{}' to be present in the input",
                file_id_column
            )
        })
}

/// Split batch into contiguous runs by file ID. Compares dictionary keys for efficiency.
/// Returns zero-copy slices. Errors on null file IDs or unexpected column type.
fn split_by_file_id_runs(
    batch: &RecordBatch,
    file_id_idx: usize,
) -> Result<Vec<(String, RecordBatch)>> {
    if batch.num_rows() == 0 {
        return Ok(Vec::new());
    }

    let dict = batch
        .column(file_id_idx)
        .as_any()
        .downcast_ref::<arrow_array::DictionaryArray<UInt16Type>>()
        .ok_or_else(|| {
            internal_datafusion_err!(
                "Expected file id column '{}' to be Dictionary<UInt16, Utf8|Utf8View>, got {:?}",
                batch.schema_ref().field(file_id_idx).name(),
                batch.column(file_id_idx).data_type()
            )
        })?;

    // Parquet reads may yield Utf8 or Utf8View depending on DataFusion settings.
    // Accept either for the synthetic file id column.
    let keys = dict.keys();

    enum FileIdValues<'a> {
        Utf8(&'a StringArray),
        Utf8View(&'a StringViewArray),
    }

    let values = if let Some(values) = dict
        .values()
        .as_ref()
        .as_any()
        .downcast_ref::<StringArray>()
    {
        FileIdValues::Utf8(values)
    } else if let Some(values) = dict
        .values()
        .as_ref()
        .as_any()
        .downcast_ref::<StringViewArray>()
    {
        FileIdValues::Utf8View(values)
    } else {
        return Err(internal_datafusion_err!(
            "Expected file id column '{}' to be Dictionary<UInt16, Utf8|Utf8View>, got {:?}",
            batch.schema_ref().field(file_id_idx).name(),
            batch.column(file_id_idx).data_type()
        ));
    };

    let file_id_for_row = |row: usize| -> String {
        let key = keys.value(row) as usize;
        match values {
            FileIdValues::Utf8(arr) => arr.value(key).to_string(),
            FileIdValues::Utf8View(arr) => arr.value(key).to_string(),
        }
    };

    if dict.is_null(0) {
        return Err(internal_datafusion_err!("file id value must not be null"));
    }

    let mut prev_key = keys.value(0);
    let mut start = 0usize;
    let mut runs = Vec::new();

    for i in 1..batch.num_rows() {
        if dict.is_null(i) {
            return Err(internal_datafusion_err!("file id value must not be null"));
        }
        let key = keys.value(i);
        if key != prev_key {
            let file_id = file_id_for_row(start);
            runs.push((file_id, batch.slice(start, i - start)));
            start = i;
            prev_key = key;
        }
    }

    let file_id = file_id_for_row(start);
    runs.push((file_id, batch.slice(start, batch.num_rows() - start)));

    Ok(runs)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::AsArray;
    use arrow::datatypes::{DataType, Field, Schema, UInt64Type};
    use arrow_array::Array;
    use arrow_array::ArrayAccessor;
    use datafusion::{
        catalog::MemTable,
        common::{ToDFSchema, stats::Precision},
        datasource::{TableProvider, physical_plan::ParquetSource},
        logical_expr::Operator,
        physical_expr::expressions::{
            BinaryExpr, Column, DynamicFilterPhysicalExpr, lit as physical_lit,
        },
        physical_expr::{Distribution, Partitioning},
        physical_plan::{
            PhysicalExpr,
            coalesce_partitions::CoalescePartitionsExec,
            collect, collect_partitioned,
            filter_pushdown::{FilterPushdownPhase, PushedDown},
            repartition::RepartitionExec,
            statistics::StatisticsContext,
        },
        physical_planner::DefaultPhysicalPlanner,
        prelude::{SessionConfig, col, lit},
        scalar::ScalarValue,
    };
    use datafusion_datasource::{
        FileRange,
        file_groups::FileGroup,
        file_scan_config::{FileScanConfig, FileScanConfigBuilder},
        source::DataSourceExec,
    };

    use super::*;
    use crate::{
        assert_batches_sorted_eq,
        delta_datafusion::{
            DeltaScanConfig, session::create_session, table_provider::next::FILE_ID_COLUMN_DEFAULT,
        },
        test_utils::{TestResult, TestTables, open_fs_path},
    };

    #[tokio::test]
    async fn test_scan_nested() -> TestResult {
        let table = open_fs_path("../test/tests/data/nested_types");
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;

        let batches = collect(scan, session.task_ctx()).await?;
        let expected = vec![
            "+----+-----------------------------+-----------------+--------------------------+",
            "| pk | struct                      | array           | map                      |",
            "+----+-----------------------------+-----------------+--------------------------+",
            "| 0  | {float64: 0.0, bool: true}  | [0]             | {}                       |",
            "| 1  | {float64: 1.0, bool: false} | [0, 1]          | {0: 0}                   |",
            "| 2  | {float64: 2.0, bool: true}  | [0, 1, 2]       | {0: 0, 1: 1}             |",
            "| 3  | {float64: 3.0, bool: false} | [0, 1, 2, 3]    | {0: 0, 1: 1, 2: 2}       |",
            "| 4  | {float64: 4.0, bool: true}  | [0, 1, 2, 3, 4] | {0: 0, 1: 1, 2: 2, 3: 3} |",
            "+----+-----------------------------+-----------------+--------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    /// The file column is materialised by this exec from the child's compact
    /// file ids, which share its name but not its values or their order, so an
    /// ordering on it must not be handed to the child.
    #[tokio::test]
    async fn test_sort_on_file_id_is_not_pushed_to_child() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan.downcast_ref::<DeltaScanExec>().unwrap();

        let schema = scan.schema();
        let sort_on = |name: &str| {
            PhysicalSortExpr::new_default(Arc::new(Column::new(
                name,
                schema.index_of(name).unwrap(),
            )))
        };
        for order in [
            vec![sort_on("file_id")],
            vec![sort_on("number"), sort_on("file_id")],
        ] {
            assert!(matches!(
                exec.try_pushdown_sort(&order)?,
                SortOrderPushdownResult::Unsupported
            ));
        }
        // A data column alone is still offered to the child.
        assert!(!matches!(
            exec.try_pushdown_sort(&[sort_on("number")])?,
            SortOrderPushdownResult::Unsupported
        ));
        Ok(())
    }

    /// The child's file-id column carries compact internal IDs while the output
    /// column of the same name and type holds public file paths, so orderings
    /// and constants on the child's file-id column must not be projected onto
    /// `DeltaScanExec`'s output properties.
    #[tokio::test]
    async fn test_file_id_equivalence_properties_not_projected_from_child() -> TestResult {
        use datafusion::physical_expr::{AcrossPartitions, ConstExpr};
        use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};

        #[derive(Debug)]
        struct PropsExec {
            properties: Arc<PlanProperties>,
        }
        impl DisplayAs for PropsExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut std::fmt::Formatter<'_>,
            ) -> std::fmt::Result {
                write!(f, "PropsExec")
            }
        }
        impl ExecutionPlan for PropsExec {
            fn name(&self) -> &'static str {
                "PropsExec"
            }
            fn properties(&self) -> &Arc<PlanProperties> {
                &self.properties
            }
            fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
                vec![]
            }
            fn with_new_children(
                self: Arc<Self>,
                _children: Vec<Arc<dyn ExecutionPlan>>,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                Ok(self)
            }
            fn execute(
                &self,
                _partition: usize,
                _context: Arc<TaskContext>,
            ) -> Result<SendableRecordBatchStream> {
                unimplemented!()
            }
            fn apply_expressions(
                &self,
                _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
            ) -> Result<TreeNodeRecursion> {
                Ok(TreeNodeRecursion::Continue)
            }
        }

        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan.downcast_ref::<DeltaScanExec>().unwrap();

        let input_schema = exec.input.schema();
        let in_file_id = Arc::new(Column::new(
            "file_id",
            input_schema.index_of("file_id").unwrap(),
        )) as Arc<dyn PhysicalExpr>;
        let in_number = Arc::new(Column::new(
            "number",
            input_schema.index_of("number").unwrap(),
        )) as Arc<dyn PhysicalExpr>;

        // Child declares `[number ASC, file_id ASC]` and `file_id = "0"` (compact internal ID).
        let mut child_eq = EquivalenceProperties::new_with_orderings(
            Arc::clone(&input_schema),
            vec![vec![
                PhysicalSortExpr::new_default(Arc::clone(&in_number)),
                PhysicalSortExpr::new_default(Arc::clone(&in_file_id)),
            ]],
        );
        child_eq.add_constants([ConstExpr::new(
            Arc::clone(&in_file_id),
            AcrossPartitions::Uniform(Some(crate::delta_datafusion::file_id::wrap_file_id_value(
                "0",
            ))),
        )])?;
        let child: Arc<dyn ExecutionPlan> = Arc::new(PropsExec {
            properties: Arc::new(PlanProperties::new(
                child_eq,
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )),
        });

        let projected = project_input_equivalence_properties(&exec.scan_plan, &child);
        let out_schema = scan.schema();
        let out_file_id = Arc::new(Column::new(
            "file_id",
            out_schema.index_of("file_id").unwrap(),
        )) as Arc<dyn PhysicalExpr>;
        let out_number = Arc::new(Column::new(
            "number",
            out_schema.index_of("number").unwrap(),
        )) as Arc<dyn PhysicalExpr>;

        // The data column's ordering carries over, while file_id's constant and ordering do not.
        assert!(projected.constants().is_empty());
        assert!(
            projected.ordering_satisfy([PhysicalSortExpr::new_default(Arc::clone(&out_number))])?
        );
        assert!(
            !projected
                .ordering_satisfy([PhysicalSortExpr::new_default(Arc::clone(&out_file_id))])?
        );
        assert!(!projected.ordering_satisfy([
            PhysicalSortExpr::new_default(out_number),
            PhysicalSortExpr::new_default(out_file_id),
        ])?);
        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider
            .scan(&session.state(), None, &[col("letter").eq(lit("b"))], None)
            .await?;

        let downcast = scan.downcast_ref::<DeltaScanExec>();
        assert!(downcast.is_some());
        assert_eq!(downcast.unwrap().file_id_column.as_deref(), Some("file_id"));

        let data = collect_partitioned(scan, session.task_ctx())
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        // Verify that file_id column is present in the result
        assert!(data[0].schema().column_with_name("file_id").is_some());
        assert_eq!(data[0].num_rows(), 1);

        // Verify file_id column has the correct type
        let schema = data[0].schema();
        let file_id_field = schema.column_with_name("file_id").unwrap().1;
        match file_id_field.data_type() {
            DataType::Dictionary(_, value_type)
                if value_type.as_ref() == &DataType::Utf8
                    || value_type.as_ref() == &DataType::Utf8View =>
            {
                // ok
            }
            other => panic!("unexpected file_id dtype: {other:?}"),
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_projection() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        // Select only data and file_id columns (both can be satisfied from metadata)
        let data_idx = provider.schema().index_of("data").unwrap();
        let file_id_idx = provider.schema().index_of("file_id").unwrap();

        let scan = provider
            .scan(
                &session.state(),
                Some(&vec![data_idx, file_id_idx]),
                &[col("letter").eq(lit("b"))],
                None,
            )
            .await?;

        // Scan could be either DeltaScanExec or DeltaScanMetaExec depending on whether
        // data column requires physical file access
        let data = collect_partitioned(scan, session.task_ctx())
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        // Should have 2 columns: data and file_id
        assert_eq!(data[0].num_columns(), 2);
        assert!(data[0].schema().column_with_name("data").is_some());
        assert!(data[0].schema().column_with_name("file_id").is_some());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_provider_does_not_force_output_when_unprojected() -> TestResult
    {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());
        let id_idx = provider.schema().index_of("id").unwrap();

        let scan = provider
            .scan(&session.state(), Some(&vec![id_idx]), &[], None)
            .await?;

        let downcast = scan.downcast_ref::<DeltaScanExec>();
        assert!(downcast.is_some());
        assert!(downcast.unwrap().file_id_column.is_none());

        let data = collect_partitioned(scan, session.task_ctx())
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        assert!(!data.is_empty());
        assert_eq!(data[0].num_columns(), 1);
        assert!(data[0].schema().column_with_name("id").is_some());
        assert!(data[0].schema().column_with_name("file_id").is_none());

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_adapts_override_schema_predicates() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/multi_partitioned");
        table.load().await?;

        let provider = crate::delta_datafusion::table_provider::next::DeltaScan::new(
            table.snapshot()?.snapshot().clone(),
            DeltaScanConfig::default().with_schema(
                crate::delta_datafusion::table_provider::next::test_multi_partitioned_override_schema(),
            ),
        )?
        .with_log_store(table.log_store());

        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        let filter = session.state().create_physical_expr(
            col("number").lt(lit(ScalarValue::TimestampMillisecond(Some(7), None))),
            &exec.schema().clone().to_dfschema()?,
        )?;

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Pre,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::Yes));

        let input_batches = collect(Arc::clone(&exec.input), session.task_ctx()).await?;
        assert!(!input_batches.is_empty());
        child_filters[0][0].predicate.evaluate(&input_batches[0])?;

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_rejects_delta_materialized_dynamic_filters()
    -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        let letter_idx = exec.schema().index_of("letter")?;
        assert!(exec.schema().field_with_name("letter").is_ok());
        assert!(exec.input.schema().field_with_name("letter").is_err());

        let letter: Arc<dyn PhysicalExpr> = Arc::new(Column::new("letter", letter_idx));
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&letter),
            Operator::Eq,
            physical_lit("a"),
        ));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(vec![letter], predicate));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_rejects_mixed_delta_materialized_dynamic_filters()
    -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let letter_idx = exec.schema().index_of("letter")?;
        let number_idx = exec.schema().index_of("number")?;
        assert!(exec.schema().field_with_name("letter").is_ok());
        assert!(exec.schema().field_with_name("number").is_ok());
        assert!(exec.input.schema().field_with_name("letter").is_err());
        assert!(exec.input.schema().field_with_name("number").is_ok());

        let letter: Arc<dyn PhysicalExpr> = Arc::new(Column::new("letter", letter_idx));
        let number: Arc<dyn PhysicalExpr> = Arc::new(Column::new("number", number_idx));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![letter, number],
            physical_lit(true),
        ));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_rejects_file_id_filters() -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());
        let id_idx = provider.schema().index_of("id")?;

        let scan = provider
            .scan(
                &session.state(),
                Some(&vec![id_idx]),
                &[col("file_id").eq(lit("file:///tmp/part-00000.parquet"))],
                None,
            )
            .await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let file_id_idx = exec.schema().index_of("file_id")?;
        let file_id: Arc<dyn PhysicalExpr> = Arc::new(Column::new("file_id", file_id_idx));
        let filter: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&file_id),
            Operator::Eq,
            physical_lit("file:///tmp/part-00000.parquet"),
        ));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_keeps_data_filter_when_file_id_filter_is_present()
    -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let file_id_idx = exec.schema().index_of("file_id")?;
        let id_idx = exec.schema().index_of("id")?;
        assert!(exec.input.schema().field_with_name("id").is_ok());
        let file_id: Arc<dyn PhysicalExpr> = Arc::new(Column::new("file_id", file_id_idx));
        let id: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", id_idx));
        let file_id_filter: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            file_id,
            Operator::Eq,
            physical_lit("file:///tmp/part-00000.parquet"),
        ));
        let id_filter: Arc<dyn PhysicalExpr> =
            Arc::new(DynamicFilterPhysicalExpr::new(vec![id], physical_lit(true)));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![file_id_filter, id_filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 2);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));
        assert!(matches!(child_filters[0][1].discriminant, PushedDown::Yes));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_keeps_parquet_dynamic_filters() -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let id_idx = exec.schema().index_of("id")?;
        assert!(exec.schema().field_with_name("id").is_ok());
        assert!(exec.input.schema().field_with_name("id").is_ok());

        let data: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", id_idx));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![data],
            physical_lit(true),
        ));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::Yes));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_skips_column_mapping_parent_filters() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/table_with_column_mapping");
        table.load().await?;

        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let filter = session.state().create_physical_expr(
            col(r#""Super Name""#).eq(lit(ScalarValue::Utf8View(Some("Timothy Lamb".to_string())))),
            &exec.schema().clone().to_dfschema()?,
        )?;

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Pre,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_groupby() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session.register_table("delta_table", provider).unwrap();

        // Query that groups by file_id to verify each file's contribution
        let df = session
            .sql("SELECT file_id, COUNT(*) as count FROM delta_table GROUP BY file_id ORDER BY file_id")
            .await
            .unwrap();
        let batches = df.collect().await?;

        // Should have 2 or more groups (one for each file)
        assert!(batches[0].num_rows() >= 2);
        assert_eq!(batches[0].num_columns(), 2);

        // Verify file_id column is present
        assert!(batches[0].schema().column_with_name("file_id").is_some());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_without_file_id() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().await?;
        let session = create_session().into_inner();

        let scan = provider
            .scan(&session.state(), None, &[col("letter").eq(lit("b"))], None)
            .await?;

        let downcast = scan.downcast_ref::<DeltaScanExec>();
        assert!(downcast.is_some());
        assert!(downcast.unwrap().file_id_column.is_none());

        let data = collect_partitioned(scan, session.task_ctx())
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        // Verify that file_id column is NOT present when not requested
        assert!(data[0].schema().column_with_name("file_id").is_none());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_all_data() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = create_session().into_inner();

        session.register_table("delta_table", provider).unwrap();

        // Query to verify file_id is present for all rows
        let df = session
            .sql("SELECT data, letter, file_id FROM delta_table WHERE letter = 'b'")
            .await
            .unwrap();
        let batches = df.collect().await?;

        // Verify the result has the expected structure
        assert_eq!(batches[0].num_rows(), 1);
        assert_eq!(batches[0].num_columns(), 3);

        // Verify all expected columns are present
        assert!(batches[0].schema().column_with_name("data").is_some());
        assert!(batches[0].schema().column_with_name("letter").is_some());
        assert!(batches[0].schema().column_with_name("file_id").is_some());

        // Verify file_id column has a value (full file path)
        let file_id_col = batches[0].column_by_name("file_id").unwrap();
        assert_eq!(file_id_col.len(), 1);

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_filter_omits_unprojected_file_id_from_final_output()
    -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session
            .register_table("delta_table", provider.clone())
            .unwrap();

        let file_id_batches = session
            .sql("SELECT CAST(file_id AS STRING) AS file_id FROM delta_table LIMIT 1")
            .await
            .unwrap()
            .collect()
            .await?;
        let file_id = file_id_batches[0].column(0).as_string_view().value(0);
        let file_id = file_id.replace('\'', "''");

        let df = session
            .sql(&format!(
                "SELECT id FROM delta_table WHERE file_id = '{file_id}'"
            ))
            .await
            .unwrap();
        let batches = df.collect().await?;

        assert_eq!(batches[0].num_columns(), 1);
        assert!(batches[0].schema().column_with_name("id").is_some());
        assert!(batches[0].schema().column_with_name("file_id").is_none());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_extract_filename() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session.register_table("delta_table", provider).unwrap();

        // Extract just the filename from the full path using SQL
        // Use REVERSE and STRPOS to find the last '/' and extract everything after it
        let df = session
            .sql(
                "SELECT
                    data,
                    letter,
                    REVERSE(SUBSTRING(REVERSE(file_id), 1, STRPOS(REVERSE(file_id), '/') - 1)) as filename
                 FROM delta_table
                 WHERE letter = 'b'"
            )
            .await
            .unwrap();
        let batches = df.collect().await?;

        // Verify the filename contains expected patterns (UUID and .parquet extension)
        let expected = vec![
            "+----------+--------+---------------------------------------------------------------------+",
            "| data     | letter | filename                                                            |",
            "+----------+--------+---------------------------------------------------------------------+",
            "| f09f9888 | b      | part-00000-b300ccc0-7096-4f4f-acf9-3811211dca3e.c000.snappy.parquet |",
            "+----------+--------+---------------------------------------------------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_multiple_files() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session.register_table("delta_table", provider).unwrap();

        // Query all data and extract filenames
        let df = session
            .sql(
                "SELECT
                    letter,
                    COUNT(*) as count,
                    REVERSE(SUBSTRING(REVERSE(file_id), 1, STRPOS(REVERSE(file_id), '/') - 1)) as filename
                 FROM delta_table
                 GROUP BY letter, file_id
                 ORDER BY letter, filename"
            )
            .await
            .unwrap();
        let batches = df.collect().await?;

        // Should have multiple groups (one for each unique file)
        assert!(batches[0].num_rows() >= 2);

        // Verify columns are present
        assert!(batches[0].schema().column_with_name("letter").is_some());
        assert!(batches[0].schema().column_with_name("count").is_some());
        assert!(batches[0].schema().column_with_name("filename").is_some());

        // Verify each group has a valid parquet filename
        //
        // DataFusion 55 changed `reverse()`'s signature from
        // `Signature::uniform(1, vec![Utf8View, Utf8, LargeUtf8])` to
        // `Signature::coercible(Native(logical_string()))` (apache/datafusion#23930).
        // The old uniform signature widened our dictionary-encoded `file_id` column to
        // `Utf8View` (first entry in the list); the new coercible signature preserves the
        // origin string type instead, so this expression now yields `Utf8` rather than
        // `Utf8View`. Normalize before asserting so the test is encoding-agnostic.
        let filename_raw = batches[0].column_by_name("filename").unwrap();
        let filename_flat = arrow::compute::cast(filename_raw, &DataType::Utf8View)?;
        let filename_col = filename_flat.as_string_view();

        for i in 0..filename_col.len() {
            let filename = filename_col.value(i);
            assert!(
                filename.ends_with(".parquet"),
                "Filename should end with .parquet: {}",
                filename
            );
            assert!(
                filename.contains("part-"),
                "Filename should contain 'part-': {}",
                filename
            );
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_data_validation() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session.register_table("delta_table", provider).unwrap();

        // Query to validate that file_id is present for each partition
        let df = session
            .sql(
                "SELECT
                    letter,
                    data,
                    REVERSE(SUBSTRING(REVERSE(file_id), 1, STRPOS(REVERSE(file_id), '/') - 1)) as filename
                 FROM delta_table
                 WHERE letter = 'b'
                 ORDER BY letter"
            )
            .await
            .unwrap();
        let batches = df.collect().await?;

        let expected = vec![
            "+--------+----------+---------------------------------------------------------------------+",
            "| letter | data     | filename                                                            |",
            "+--------+----------+---------------------------------------------------------------------+",
            "| b      | f09f9888 | part-00000-b300ccc0-7096-4f4f-acf9-3811211dca3e.c000.snappy.parquet |",
            "+--------+----------+---------------------------------------------------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_statistics() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/all_primitive_types");
        table.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        // for scans without prodicates, we gather only top level statistic
        // and omit collecting column level statistics
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let statistics = StatisticsContext::new().compute(scan.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(statistics.num_rows, Precision::Exact(5));
        assert_eq!(statistics.total_byte_size, Precision::Inexact(3240));
        for col_stat in statistics.column_statistics.iter() {
            assert_eq!(col_stat.null_count, Precision::Absent);
            assert_eq!(col_stat.min_value, Precision::Absent);
            assert_eq!(col_stat.max_value, Precision::Absent);
        }

        // for scans with predicates, we gather full statistics
        let predicates = table
            .snapshot()?
            .schema()
            .field_names()
            .map(|c| col(c).is_not_null())
            .collect::<Vec<_>>();
        let scan = provider
            .scan(&session.state(), None, &predicates, None)
            .await?;
        let statistics = StatisticsContext::new().compute(scan.as_ref(), &StatisticsArgs::new())?;
        for (col_stat, field) in statistics
            .column_statistics
            .iter()
            .zip(provider.schema().fields())
        {
            // skip boolean and binary columns as they do not have min/max stats
            if matches!(
                field.data_type(),
                &DataType::Boolean | &DataType::Binary | &DataType::BinaryView
            ) {
                assert!(matches!(col_stat.null_count, Precision::Inexact(_)));
                continue;
            }
            assert!(matches!(col_stat.null_count, Precision::Inexact(_)));
            assert!(matches!(col_stat.min_value, Precision::Inexact(_)));
            assert!(matches!(col_stat.max_value, Precision::Inexact(_)));
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_statistics_column_mapping() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/column_mapping");
        table.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        // for scans with predicates, we gather full statistics
        let predicates = table
            .snapshot()?
            .schema()
            .field_names()
            .map(|c| col(c).is_not_null())
            .collect::<Vec<_>>();
        let scan = provider
            .scan(&session.state(), None, &predicates, None)
            .await?;
        let statistics = StatisticsContext::new().compute(scan.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(
            statistics.column_statistics.len(),
            provider.schema().fields().len()
        );
        for col_stat in statistics.column_statistics.iter() {
            assert!(matches!(col_stat.null_count, Precision::Inexact(_)));
            assert!(matches!(col_stat.min_value, Precision::Inexact(_)));
            assert!(matches!(col_stat.max_value, Precision::Inexact(_)));
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_statistics_partitioned() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/multi_partitioned");
        table.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        // for scans with predicates, we gather full statistics
        let predicates = table
            .snapshot()?
            .schema()
            .field_names()
            .map(|c| col(c).is_not_null())
            .collect::<Vec<_>>();
        let scan = provider
            .scan(&session.state(), None, &predicates, None)
            .await?;
        let statistics = StatisticsContext::new().compute(scan.as_ref(), &StatisticsArgs::new())?;
        for (col_stat, _field) in statistics
            .column_statistics
            .iter()
            .zip(provider.schema().fields())
        {
            assert!(matches!(
                col_stat.null_count,
                Precision::Exact(_) | Precision::Inexact(_)
            ));
            assert!(matches!(
                col_stat.min_value,
                Precision::Exact(_) | Precision::Inexact(_)
            ));
            assert!(matches!(
                col_stat.max_value,
                Precision::Exact(_) | Precision::Inexact(_)
            ));
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_deletion_vectors() -> TestResult {
        let table = open_fs_path("../test/tests/data/deletion_vectors");
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;

        let downcast = scan.downcast_ref::<DeltaScanExec>();
        assert!(downcast.is_some(), "Expected DeltaScanExec for DV test");

        let batches = collect(scan, session.task_ctx()).await?;

        let expected = vec![
            "+--------+-----+------------+",
            "| letter | int | date       |",
            "+--------+-----+------------+",
            "| b      | 228 | 1978-12-01 |",
            "+--------+-----+------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_unsafe_pushdowns() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], Some(1)).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        assert!(!exec.supports_limit_pushdown());
        assert!(matches!(
            exec.cardinality_effect(),
            CardinalityEffect::LowerEqual
        ));
        assert_eq!(exec.fetch(), None);
        assert!(exec.with_fetch(Some(1)).is_none());

        let int_idx = exec.schema().index_of("int")?;
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("int", int_idx))],
            physical_lit(true),
        ));
        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;
        assert!(matches!(
            description.parent_filters()[0][0].discriminant,
            PushedDown::No
        ));

        let batches = collect(scan, session.task_ctx()).await?;
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            1,
            "the limit must run after DV filtering removes four rows"
        );

        Ok(())
    }

    #[tokio::test]
    #[expect(deprecated)]
    async fn test_dv_scan_rejects_row_dropping_child_rewrites() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");
        let source_exec = exec
            .input
            .downcast_ref::<DataSourceExec>()
            .expect("fixture must produce one DataSourceExec");
        let config = source_exec
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .expect("DataSourceExec must hold a parquet FileScanConfig");

        let mut fragment = config.file_groups[0][0].clone();
        fragment.range = Some(FileRange {
            start: 0,
            end: i64::try_from(fragment.object_meta.size / 2)?,
        });
        let fragmented_config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(vec![FileGroup::new(vec![fragment])])
            .with_output_partitioning(Some(Partitioning::UnknownPartitioning(1)))
            .build();
        let fragmented = DataSourceExec::from_data_source(fragmented_config);
        let coalesced: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(fragmented));

        let result = Arc::new(exec.clone()).replace_children(
            vec![coalesced],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );
        assert!(
            result.is_err(),
            "coalescing to one output must not hide ranged DV file fragments"
        );

        let limited_config = FileScanConfigBuilder::from(config.clone())
            .with_limit(Some(1))
            .build();
        let limited: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(limited_config);
        let limited_result = Arc::new(exec.clone()).replace_children(
            vec![limited],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );

        let rebuilt: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config.clone());
        assert!(
            Arc::new(exec.clone())
                .with_new_children(vec![rebuilt])
                .is_ok()
        );

        let parquet_source = config
            .file_source
            .downcast_ref::<ParquetSource>()
            .expect("FileScanConfig must hold ParquetSource");
        let rebound_config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(parquet_source.clone()))
            .build();
        let rebound: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(rebound_config);
        assert!(
            Arc::new(exec.clone())
                .with_new_children(vec![rebound])
                .is_err(),
            "legacy child replacement must retain the planned Parquet reader"
        );
        let mut changed_groups = config.file_groups.clone();
        changed_groups[0][0].object_meta.size += 1;
        let changed_config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(changed_groups)
            .with_output_partitioning(config.output_partitioning.clone())
            .build();
        let changed: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(changed_config);
        assert!(
            Arc::new(exec.clone())
                .with_new_children(vec![changed])
                .is_err(),
            "DV child replacement must retain validated object metadata"
        );
        let filtered_config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(parquet_source.with_predicate(physical_lit(false))))
            .build();
        let filtered: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(filtered_config);
        let filtered_result = Arc::new(exec.clone()).replace_children(
            vec![filtered],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );
        assert!(
            limited_result.is_err() && filtered_result.is_err(),
            "DeltaScanExec must reject child rewrites that remove rows: limit={}, predicate={}",
            limited_result.is_err(),
            filtered_result.is_err()
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_downgrades_all_exact_physical_statistics() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        let mut physical = Statistics::new_unknown(exec.input.schema().as_ref());
        physical.num_rows = Precision::Exact(5);
        physical.total_byte_size = Precision::Exact(1_006);
        let first_column = physical
            .column_statistics
            .first_mut()
            .expect("DV fixture must read at least one physical column");
        first_column.byte_size = Precision::Exact(128);
        first_column.sum_value = Precision::Exact(ScalarValue::Int64(Some(42)));

        let logical = exec.map_statistics(physical, None)?;
        assert_eq!(logical.num_rows, Precision::Inexact(5));
        assert_eq!(logical.total_byte_size, Precision::Inexact(1_006));
        assert_eq!(
            logical.column_statistics[0].byte_size,
            Precision::Inexact(128)
        );
        assert_eq!(
            logical.column_statistics[0].sum_value,
            Precision::Inexact(ScalarValue::Int64(Some(42)))
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_optimized_multi_group_dv_scan_is_concurrently_repeatable() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let config = SessionConfig::new().with_target_partitions(2);
        let session = Arc::new(datafusion::prelude::SessionContext::new_with_config(config));
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");
        let source_exec = exec
            .input
            .downcast_ref::<DataSourceExec>()
            .expect("fixture must produce one DataSourceExec");
        let source_config = source_exec
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .expect("DataSourceExec must hold a parquet FileScanConfig");
        let original_file = source_config.file_groups[0][0].clone();
        let original_file_id = exec
            .dv_state
            .entries()
            .and_then(|entries| {
                entries
                    .iter()
                    .find(|(_, entry)| entry.keep_mask.is_some())
                    .map(|(id, _)| id.clone())
            })
            .expect("fixture must have one deletion vector mask");

        let duplicate_file_id = "duplicate".to_string();
        let source_url = url::Url::parse(&format!(
            "{}{}",
            source_config.object_store_url.as_str(),
            original_file.object_meta.location.as_ref()
        ))?;
        let source_path = source_url.to_file_path().map_err(|_| {
            std::io::Error::other(format!("fixture requires a file URL: {source_url}"))
        })?;
        let temp_dir = tempfile::tempdir()?;
        let duplicate_path = temp_dir.path().join("duplicate.parquet");
        std::fs::copy(&source_path, &duplicate_path)?;
        let duplicate_location = object_store::path::Path::from_filesystem_path(&duplicate_path)?;

        let mut duplicate_file = original_file.clone();
        duplicate_file.object_meta.location = duplicate_location.clone();
        let duplicate_object_meta = duplicate_file.object_meta.clone();
        duplicate_file.partition_values =
            vec![crate::delta_datafusion::file_id::wrap_file_id_value(
                duplicate_file_id.clone(),
            )];
        let grouped_config = FileScanConfigBuilder::from(source_config.clone())
            .with_file_groups(vec![
                FileGroup::new(vec![original_file]),
                FileGroup::new(vec![duplicate_file]),
            ])
            .with_output_partitioning(Some(Partitioning::UnknownPartitioning(2)))
            .build();
        let grouped_input = DataSourceExec::from_data_source(grouped_config);

        let mut entries = exec.dv_state.entries().unwrap().as_ref().clone();
        let duplicate_entry = entries
            .get(&original_file_id)
            .expect("fixture must provide the original mask")
            .clone();
        entries.insert(duplicate_file_id.clone(), duplicate_entry);
        let mut identities = exec
            .dv_state
            .physical_file_identities()
            .expect("fixture must provide physical DV identities")
            .clone();
        identities.insert(
            duplicate_file_id.clone(),
            super::super::PhysicalFileIdentity {
                object_store_url: source_config.object_store_url.clone(),
                object_meta: duplicate_object_meta,
            },
        );
        let dv_state = DvExecutionState::Physical {
            entries: Arc::new(entries),
            physical_file_identities: Arc::new(identities),
        };

        let grouped_scan: Arc<dyn ExecutionPlan> = Arc::new(DeltaScanExec::new(
            Arc::clone(&exec.scan_plan),
            grouped_input,
            Arc::clone(&exec.transforms),
            dv_state,
            Arc::clone(&exec.public_file_ids),
            exec.partition_stats.clone(),
            ExecutionPlanMetricsSet::new(),
        ));

        let optimized = DefaultPhysicalPlanner::default().optimize_physical_plan(
            grouped_scan,
            &session.state(),
            |_, _| {},
        )?;
        let optimized_scan = optimized
            .downcast_ref::<DeltaScanExec>()
            .expect("optimizer must retain DeltaScanExec");
        assert!(
            optimized_scan
                .input
                .downcast_ref::<CoalescePartitionsExec>()
                .is_some(),
            "fixture must exercise multiple file groups under one coalescing node"
        );

        let (first, second) = tokio::join!(
            collect(Arc::clone(&optimized), session.task_ctx()),
            collect(optimized, session.task_ctx())
        );
        let expected = vec![
            "+--------+-----+------------+",
            "| letter | int | date       |",
            "+--------+-----+------------+",
            "| b      | 228 | 1978-12-01 |",
            "| b      | 228 | 1978-12-01 |",
            "+--------+-----+------------+",
        ];
        assert_batches_sorted_eq!(&expected, &first?);
        assert_batches_sorted_eq!(&expected, &second?);

        Ok(())
    }

    // DV test helpers
    const DV_TABLE_PATH: &str = "../test/tests/data/deletion_vectors";

    fn physical_dv_fixture() -> TestResult<tempfile::TempDir> {
        use delta_kernel::actions::deletion_vector_writer::{
            KernelDeletionVector, StreamingDeletionVectorWriter,
        };
        use parquet::arrow::ArrowWriter;
        use serde_json::json;

        let dir = tempfile::tempdir()?;
        std::fs::create_dir(dir.path().join("_delta_log"))?;
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let mut adds = Vec::new();
        for (file_index, ids) in [vec![0, 1, 2, 3, 4, 5], vec![6, 7]].into_iter().enumerate() {
            let path = format!("part-{file_index}.parquet");
            let file = std::fs::File::create(dir.path().join(&path))?;
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), None)?;
            for group in ids.chunks(3) {
                writer.write(&RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(arrow_array::Int64Array::from(group.to_vec()))],
                )?)?;
                writer.flush()?;
            }
            writer.close()?;
            let mut add = json!({
                "path": path,
                "partitionValues": {},
                "size": std::fs::metadata(dir.path().join(&path))?.len(),
                "modificationTime": 0,
                "dataChange": true,
                "stats": json!({"numRecords": ids.len()}).to_string(),
            });
            if file_index == 0 {
                let dv_path = dir.path().join("dv-0.bin");
                let mut output = std::fs::File::create(&dv_path)?;
                let mut writer = StreamingDeletionVectorWriter::new(&mut output);
                let mut dv = KernelDeletionVector::new();
                dv.add_deleted_row_indexes([0, 2, 4]);
                let written = writer.write_deletion_vector(dv)?;
                writer.finalize()?;
                add["deletionVector"] = json!({
                    "storageType": "p",
                    "pathOrInlineDv": url::Url::from_file_path(dv_path).unwrap().as_str(),
                    "offset": written.offset,
                    "sizeInBytes": written.size_in_bytes,
                    "cardinality": 3,
                });
            }
            adds.push(json!({"add": add}));
        }
        let table_schema = json!({"type":"struct","fields":[{
            "name":"id","type":"long","nullable":false,"metadata":{}
        }]});
        let mut actions = vec![
            json!({"protocol":{"minReaderVersion":3,"minWriterVersion":7,
                "readerFeatures":["deletionVectors"],"writerFeatures":["deletionVectors"]}}),
            json!({"metaData":{"id":"c75e5410-d53e-4fb3-b848-2e595cda0001",
                "format":{"provider":"parquet","options":{}},
                "schemaString":table_schema.to_string(),"partitionColumns":[],"configuration":{}}}),
        ];
        actions.extend(adds);
        std::fs::write(
            dir.path().join("_delta_log/00000000000000000000.json"),
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn physical_dv_fixture_without_ordinals() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataWriter, RowGroupMetaData};
        use parquet::file::writer::TrackedWrite;
        use std::io::Write;

        let dir = physical_dv_fixture()?;
        let path = dir.path().join("part-0.parquet");
        let bytes = std::fs::read(&path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes.clone()))?;
        let original = reader.metadata();
        let groups = original
            .row_groups()
            .iter()
            .map(|group| {
                let mut builder = RowGroupMetaData::builder(group.schema_descr_ptr())
                    .set_column_metadata(group.columns().to_vec())
                    .set_num_rows(group.num_rows())
                    .set_total_byte_size(group.total_byte_size())
                    .set_sorting_columns(group.sorting_columns().cloned());
                if let Some(offset) = group.file_offset() {
                    builder = builder.set_file_offset(offset);
                }
                builder.build()
            })
            .collect::<parquet::errors::Result<Vec<_>>>()?;
        assert!(groups.iter().all(|group| group.ordinal().is_none()));
        let metadata = ParquetMetaData::new(original.file_metadata().clone(), groups);
        let footer_len =
            u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into()?) as usize;
        let mut rewritten = Vec::new();
        let mut output = TrackedWrite::new(&mut rewritten);
        output.write_all(&bytes[..bytes.len() - 8 - footer_len])?;
        ParquetMetaDataWriter::new_with_tracked(output, &metadata).finish()?;
        std::fs::write(path, &rewritten)?;

        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(rewritten.len());
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    #[derive(Debug)]
    struct FooterCountingStore {
        inner: Arc<dyn object_store::ObjectStore>,
        dv_size: u64,
        dv_reads: std::sync::atomic::AtomicUsize,
        dv_footer_reads: std::sync::atomic::AtomicUsize,
        non_dv_reads: std::sync::atomic::AtomicUsize,
    }

    impl std::fmt::Display for FooterCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FooterCountingStore")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for FooterCountingStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            use object_store::GetRange;
            use std::sync::atomic::Ordering;

            if location.as_ref().ends_with("part-0.parquet") {
                self.dv_reads.fetch_add(1, Ordering::Relaxed);
                if matches!(
                    opts.range,
                    Some(GetRange::Bounded(ref range)) if range.end == self.dv_size
                ) {
                    self.dv_footer_reads.fetch_add(1, Ordering::Relaxed);
                }
            } else if location.as_ref().ends_with("part-1.parquet") {
                self.non_dv_reads.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.get_opts(location, opts).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            opts: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_reserved_file_column_name() -> TestResult {
        let fixture = physical_dv_fixture()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_column(super::super::PHYSICAL_POSITION_COLUMN)
            .await?;
        let session = create_session().into_inner();
        let error = provider
            .scan(&session.state(), None, &[], None)
            .await
            .expect_err("reserved file column name must be rejected");
        assert!(error.to_string().contains("physical position"));
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_reserved_parquet_column_name() -> TestResult {
        use parquet::arrow::ArrowWriter;

        let fixture = physical_dv_fixture()?;
        let path = fixture.path().join("part-0.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                super::super::PHYSICAL_POSITION_COLUMN,
                DataType::Int64,
                false,
            ),
        ]));
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(&path)?, Arc::clone(&schema), None)?;
        writer.write(&RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![0, 1, 2, 3, 4, 5])),
                Arc::new(arrow_array::Int64Array::from(vec![0, 1, 2, 3, 4, 5])),
            ],
        )?)?;
        writer.close()?;

        let log = fixture.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(std::fs::metadata(&path)?.len());
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;

        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = create_session().into_inner();
        let error = provider
            .scan(&session.state(), None, &[], None)
            .await
            .expect_err("reserved on-disk column name must be rejected");
        assert!(
            error.to_string().contains("Parquet field collides"),
            "{error}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_footer_is_loaded_once_and_non_dv_footer_is_not_planned() -> TestResult {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use std::sync::atomic::Ordering;

        let fixture = physical_dv_fixture()?;
        let dv_bytes = std::fs::read(fixture.path().join("part-0.parquet"))?;
        let metadata = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(dv_bytes))?;
        assert!(metadata.metadata().row_groups().iter().all(|group| {
            group.columns().iter().all(|column| {
                column.column_index_offset().is_some() && column.offset_index_offset().is_some()
            })
        }));
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().await?;
        let session = create_session().into_inner();
        let store_url = datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
        let inner = session.runtime_env().object_store(&store_url)?;
        let store = Arc::new(FooterCountingStore {
            inner,
            dv_size: std::fs::metadata(fixture.path().join("part-0.parquet"))?.len(),
            dv_reads: Default::default(),
            dv_footer_reads: Default::default(),
            non_dv_reads: Default::default(),
        });
        session
            .runtime_env()
            .register_object_store(store_url.as_ref(), store.clone());
        let plan = provider.scan(&session.state(), None, &[], None).await?;
        let planned_reads = store.dv_footer_reads.load(Ordering::Relaxed);
        assert_eq!(planned_reads, 1, "DV footer must be validated once");
        assert_eq!(
            store.dv_reads.load(Ordering::Relaxed),
            2,
            "planning must read only the DV footer, not page indexes"
        );
        assert_eq!(
            store.non_dv_reads.load(Ordering::Relaxed),
            0,
            "planning must not read unrelated Parquet files"
        );
        for _ in 0..2 {
            collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert_eq!(
                store.dv_footer_reads.load(Ordering::Relaxed),
                planned_reads,
                "execution must reuse the validated DV footer"
            );
        }
        let runtime_cache = session
            .runtime_env()
            .cache_manager
            .get_file_metadata_cache();
        let dv_path =
            object_store::path::Path::from_filesystem_path(fixture.path().join("part-0.parquet"))?;
        let non_dv_path =
            object_store::path::Path::from_filesystem_path(fixture.path().join("part-1.parquet"))?;
        assert!(runtime_cache.get(&dv_path).is_none());
        assert!(runtime_cache.get(&non_dv_path).is_some());
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_footer_cache_ignores_runtime_limit() -> TestResult {
        use std::sync::atomic::Ordering;

        let fixture = physical_dv_fixture()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().await?;
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_metadata_cache_limit(0)
            .build_arc()?;
        let session =
            datafusion::prelude::SessionContext::new_with_config_rt(SessionConfig::new(), runtime);
        let store_url = datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
        let inner = session.runtime_env().object_store(&store_url)?;
        let store = Arc::new(FooterCountingStore {
            inner,
            dv_size: std::fs::metadata(fixture.path().join("part-0.parquet"))?.len(),
            dv_reads: Default::default(),
            dv_footer_reads: Default::default(),
            non_dv_reads: Default::default(),
        });
        session
            .runtime_env()
            .register_object_store(store_url.as_ref(), store.clone());

        let plan = provider.scan(&session.state(), None, &[], None).await?;
        assert_eq!(store.dv_footer_reads.load(Ordering::Relaxed), 1);
        for _ in 0..2 {
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);
            assert_eq!(store.dv_footer_reads.load(Ordering::Relaxed), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_physical_dv_scan_preserves_live_rows_and_merge_ordinals() -> TestResult {
        use futures::StreamExt;

        let fixture = physical_dv_fixture()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_row_index_column("row_ordinal")
            .await?;
        let session = datafusion::prelude::SessionContext::new_with_config(
            SessionConfig::new().with_batch_size(2),
        );
        session.register_table("t", provider)?;
        let plan = session
            .sql("select id, row_ordinal from t")
            .await?
            .create_physical_plan()
            .await?;
        let mut first = plan.execute(0, session.task_ctx())?;
        assert!(first.next().await.transpose()?.is_some());
        drop(first);

        for _ in 0..2 {
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert!(
                batches
                    .iter()
                    .all(|batch| batch.schema().fields().len() == 2)
            );
            assert_batches_sorted_eq!(
                [
                    "+----+-------------+",
                    "| id | row_ordinal |",
                    "+----+-------------+",
                    "| 1  | 1           |",
                    "| 3  | 2           |",
                    "| 5  | 3           |",
                    "| 6  | 1           |",
                    "| 7  | 2           |",
                    "+----+-------------+",
                ],
                &batches
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_with_omitted_on_disk_row_group_ordinals() -> TestResult {
        let fixture = physical_dv_fixture_without_ordinals()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().await?;
        let session = create_session().into_inner();
        let plan = provider.scan(&session.state(), None, &[], None).await?;
        let batches = collect(plan, session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 1  |", "| 3  |", "| 5  |", "| 6  |", "| 7  |",
                "+----+",
            ],
            &batches
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_missing_deletion_vector_reaches_both_public_callers() -> TestResult {
        let fixture = physical_dv_fixture()?;
        std::fs::remove_file(fixture.path().join("dv-0.bin"))?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = create_session().into_inner();
        assert!(
            provider
                .scan(&session.state(), None, &[], None)
                .await
                .is_err()
        );
        assert!(provider.deletion_vectors(&session.state()).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_deletion_vector_cardinality_mismatch_reaches_both_public_callers() -> TestResult {
        let fixture = physical_dv_fixture()?;
        let log = fixture.path().join("_delta_log/00000000000000000000.json");
        let actions = std::fs::read_to_string(&log)?;
        let changed = actions.replace("\"cardinality\":3", "\"cardinality\":2");
        assert_ne!(changed, actions);
        std::fs::write(log, changed)?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = create_session().into_inner();
        assert!(
            provider
                .scan(&session.state(), None, &[], None)
                .await
                .is_err()
        );
        assert!(provider.deletion_vectors(&session.state()).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_log_and_parquet_row_count_mismatch() -> TestResult {
        let fixture = physical_dv_fixture()?;
        let log = fixture.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["stats"] = serde_json::Value::String(r#"{"numRecords":7}"#.into());
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = create_session().into_inner();
        let error = provider
            .scan(&session.state(), None, &[], None)
            .await
            .expect_err("mismatched physical count must reject the scan");
        assert!(error.to_string().contains("physical row counts disagree"));
        Ok(())
    }

    async fn dv_kernel_type_and_int32_scan_plan()
    -> TestResult<(KernelDataType, Arc<KernelScanPlan>)> {
        use arrow::datatypes::{Field, Schema};

        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("Expected DeltaScanExec");

        let kernel_type = Arc::clone(exec.scan_plan.scan.logical_schema()).into();

        let mut scan_plan = exec.scan_plan.as_ref().clone();
        scan_plan.contract.result_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )]));
        scan_plan.contract.output_schema = Arc::clone(&scan_plan.contract.result_schema);
        scan_plan.contract.result_projection = None;
        scan_plan.parquet_read_schema = Arc::clone(&scan_plan.contract.result_schema);

        Ok((kernel_type, Arc::new(scan_plan)))
    }

    async fn int32_scan_plan() -> TestResult<(KernelDataType, Arc<KernelScanPlan>)> {
        use arrow::datatypes::{Field, Schema};

        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("Expected DeltaScanExec");

        let kernel_type = Arc::clone(exec.scan_plan.scan.logical_schema()).into();

        let mut scan_plan = exec.scan_plan.as_ref().clone();
        scan_plan.contract.result_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )]));
        scan_plan.contract.output_schema = Arc::clone(&scan_plan.contract.result_schema);
        scan_plan.contract.result_projection = None;
        scan_plan.parquet_read_schema = Arc::clone(&scan_plan.contract.result_schema);

        Ok((kernel_type, Arc::new(scan_plan)))
    }

    fn selection_vectors_f1_f2() -> HashMap<String, Vec<bool>> {
        HashMap::from([
            ("f1".to_string(), vec![true, false]),
            ("f2".to_string(), vec![false, true]),
        ])
    }

    fn value_and_file_id_batch(
        values: &[i32],
        file_ids: &[Option<&str>],
        file_id_nullable: bool,
    ) -> TestResult<RecordBatch> {
        use arrow::datatypes::{Field, Schema};
        use arrow_array::{DictionaryArray, Int32Array};

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, false),
            Field::new(
                FILE_ID_COLUMN_DEFAULT,
                DataType::Dictionary(DataType::UInt16.into(), DataType::Utf8.into()),
                file_id_nullable,
            ),
        ]));

        let mut file_id_builder =
            arrow_array::builder::StringDictionaryBuilder::<UInt16Type>::new();
        for file_id in file_ids {
            match file_id {
                Some(file_id) => file_id_builder.append_value(file_id),
                None => file_id_builder.append_null(),
            }
        }
        let file_id: DictionaryArray<UInt16Type> = file_id_builder.finish();

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(values.to_vec())),
                Arc::new(file_id),
            ],
        )?;

        Ok(batch)
    }

    fn with_positions(
        batch: RecordBatch,
        positions: impl Into<arrow_array::Int64Array>,
    ) -> TestResult<RecordBatch> {
        let mut fields = batch.schema().fields().to_vec();
        fields.push(Arc::new(Field::new(
            super::super::PHYSICAL_POSITION_COLUMN,
            DataType::Int64,
            true,
        )));
        let mut columns = batch.columns().to_vec();
        columns.push(Arc::new(positions.into()));
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?)
    }

    fn test_scan_stream(
        scan_plan: Arc<KernelScanPlan>,
        kernel_type: KernelDataType,
        selection_vectors: HashMap<String, Vec<bool>>,
        input_batches: Vec<RecordBatch>,
        file_id_column: Option<String>,
    ) -> DeltaScanStream {
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;

        let input_schema = input_batches
            .first()
            .map(|b| b.schema())
            .unwrap_or_else(|| Arc::clone(&scan_plan.contract.output_schema));
        let input_file_id_column = scan_plan.contract.file_id_field.name().clone();
        let mut public_file_ids = super::super::PublicFileIdMap::default();
        for file_id in selection_vectors.keys() {
            public_file_ids.insert(file_id.clone(), file_id.clone());
        }
        for batch in &input_batches {
            if let Ok(file_id_idx) = file_id_column_idx(batch, &input_file_id_column) {
                for (file_id, _) in
                    split_by_file_id_runs(batch, file_id_idx).expect("valid test file ids")
                {
                    public_file_ids.entry(file_id.clone()).or_insert(file_id);
                }
            }
        }

        let input = Box::pin(RecordBatchStreamAdapter::new(
            input_schema,
            futures::stream::iter(input_batches.into_iter().map(Ok)),
        ));

        let schema_adapter =
            super::super::SchemaAdapter::new(Arc::clone(&scan_plan.contract.result_schema));
        let row_index_field = scan_plan.contract.retained_row_index_field();
        let entries = (!selection_vectors.is_empty()).then(|| {
            Arc::new(
                selection_vectors
                    .into_iter()
                    .map(|(id, mask)| {
                        (
                            id,
                            DeletionVectorEntry {
                                keep_mask: Some(mask),
                                row_count: Some(100),
                            },
                        )
                    })
                    .collect(),
            )
        });
        DeltaScanStream {
            scan_plan,
            kernel_type,
            input,
            baseline_metrics: BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            transforms: Arc::new(HashMap::new()),
            entries,
            public_file_ids: Arc::new(public_file_ids),
            input_file_id_column,
            file_id_column,
            row_index_field,
            row_index_by_file: HashMap::new(),
            pending: VecDeque::new(),
            schema_adapter,
        }
    }

    fn retain_row_index(scan_plan: Arc<KernelScanPlan>, column: &str) -> Arc<KernelScanPlan> {
        let mut scan_plan = scan_plan.as_ref().clone();
        let row_index_field = Arc::new(Field::new(column, DataType::UInt64, false));
        let mut fields = scan_plan.contract.result_schema.fields().to_vec();
        // Keep the same row index field order as ProjectedScanContract::try_new.
        fields.push(row_index_field.clone());
        scan_plan.contract.output_schema = Arc::new(Schema::new(fields));
        scan_plan.contract.row_index_field = Some(row_index_field);
        scan_plan.contract.retain_row_index = true;
        Arc::new(scan_plan)
    }

    fn row_ordinals(batch: &RecordBatch, column: &str) -> Vec<u64> {
        batch
            .column_by_name(column)
            .expect("row ordinal column")
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec()
    }

    #[tokio::test]
    async fn test_required_input_distribution_tracks_retained_row_index_contract() -> TestResult {
        let (_kernel_type, scan_plan) = int32_scan_plan().await?;
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let distribution = exec.input_distribution_requirements();
        assert!(
            matches!(
                distribution.child_distribution(0),
                Some(Distribution::UnspecifiedDistribution)
            ),
            "unexpected distribution: {distribution:?}"
        );

        let retained_exec = DeltaScanExec::new(
            retain_row_index(scan_plan, "row_ordinal"),
            Arc::clone(&exec.input),
            Arc::clone(&exec.transforms),
            exec.dv_state.clone(),
            Arc::clone(&exec.public_file_ids),
            exec.partition_stats.clone(),
            exec.metrics.clone(),
        );

        let distribution = retained_exec.input_distribution_requirements();
        assert!(
            matches!(
                distribution.child_distribution(0),
                Some(Distribution::SinglePartition)
            ),
            "unexpected distribution: {distribution:?}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_retained_row_index_execute_rejects_multi_partition_child() -> TestResult {
        let (_kernel_type, scan_plan) = int32_scan_plan().await?;
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let repartitioned_input = Arc::new(RepartitionExec::try_new(
            Arc::clone(&exec.input),
            Partitioning::RoundRobinBatch(2),
        )?);

        let retained_exec = DeltaScanExec::new(
            retain_row_index(scan_plan, "row_ordinal"),
            repartitioned_input,
            Arc::clone(&exec.transforms),
            exec.dv_state.clone(),
            Arc::clone(&exec.public_file_ids),
            exec.partition_stats.clone(),
            exec.metrics.clone(),
        );

        let err = match retained_exec.execute(0, session.task_ctx()) {
            Ok(_) => panic!("retained row-index scans must reject multi-partition children"),
            Err(err) => err,
        };

        assert!(
            err.to_string()
                .contains("retained row indexes require a single input partition"),
            "unexpected error: {err}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_repartitioned_recomputes_properties_and_executes_all_rows() -> TestResult {
        let (_kernel_type, scan_plan) = int32_scan_plan().await?;
        let first = value_and_file_id_batch(&[10], &[Some("f1")], false)?;
        let second = value_and_file_id_batch(&[20], &[Some("f2")], false)?;
        let input_schema = first.schema();
        let table = MemTable::try_new(input_schema, vec![vec![first, second]])?;
        let session = Arc::new(create_session().into_inner());
        let input = table.scan(&session.state(), None, &[], None).await?;

        let mut public_file_ids = super::super::PublicFileIdMap::default();
        public_file_ids.insert("f1".to_string(), "f1".to_string());
        public_file_ids.insert("f2".to_string(), "f2".to_string());
        let exec = DeltaScanExec::new(
            scan_plan,
            input,
            Arc::new(HashMap::new()),
            DvExecutionState::NotPresent,
            Arc::new(public_file_ids),
            HashMap::new(),
            ExecutionPlanMetricsSet::new(),
        );

        let repartitioned = exec
            .repartitioned(2, &ConfigOptions::new())?
            .expect("MemoryExec::repartitioned returned None for two batches");
        let child_partition_count = repartitioned.children()[0]
            .properties()
            .partitioning
            .partition_count();

        assert_eq!(child_partition_count, 2);
        assert_eq!(
            repartitioned.properties().partitioning.partition_count(),
            child_partition_count,
            "wrapper partition count must match its child"
        );

        let row_count = collect(repartitioned, session.task_ctx())
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>();
        assert_eq!(row_count, 2, "repartitioned plan must return two rows");
        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_appends_row_ordinals_from_scan_contract() -> TestResult {
        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let scan_plan = retain_row_index(scan_plan, "row_ordinal");
        let batch = value_and_file_id_batch(&[10, 11], &[Some("f1"), Some("f1")], false)?;

        let mut stream = test_scan_stream(scan_plan, kernel_type, HashMap::new(), Vec::new(), None);

        assert!(stream.schema().column_with_name("row_ordinal").is_some());
        let outputs = stream.batch_project(batch)?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(row_ordinals(&outputs[0], "row_ordinal"), vec![1, 2]);

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_resets_row_ordinals_per_file() -> TestResult {
        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let scan_plan = retain_row_index(scan_plan, "row_ordinal");
        let batch = value_and_file_id_batch(
            &[10, 11, 20, 21],
            &[Some("f1"), Some("f1"), Some("f2"), Some("f2")],
            false,
        )?;

        let mut stream = test_scan_stream(scan_plan, kernel_type, HashMap::new(), Vec::new(), None);

        let outputs = stream.batch_project(batch)?;
        assert_eq!(outputs.len(), 2);
        assert_eq!(row_ordinals(&outputs[0], "row_ordinal"), vec![1, 2]);
        assert_eq!(row_ordinals(&outputs[1], "row_ordinal"), vec![1, 2]);

        Ok(())
    }

    #[tokio::test]
    async fn test_poll_next_continues_row_ordinals_across_batches_for_same_file() -> TestResult {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let scan_plan = retain_row_index(scan_plan, "row_ordinal");
        let first = value_and_file_id_batch(&[10, 11], &[Some("f1"), Some("f1")], false)?;
        let second = value_and_file_id_batch(&[12, 13], &[Some("f1"), Some("f1")], false)?;

        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::new(),
            vec![first, second],
            None,
        );

        let batch1 = stream.next().await.transpose()?.expect("first batch");
        let batch2 = stream.next().await.transpose()?.expect("second batch");
        assert!(stream.next().await.is_none());
        assert_eq!(row_ordinals(&batch1, "row_ordinal"), vec![1, 2]);
        assert_eq!(row_ordinals(&batch2, "row_ordinal"), vec![3, 4]);

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_splits_mixed_file_batches_for_dv_masks() -> TestResult {
        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let selection_vectors = selection_vectors_f1_f2();

        let batch = with_positions(
            value_and_file_id_batch(
                &[10, 11, 20, 21],
                &[Some("f1"), Some("f1"), Some("f2"), Some("f2")],
                false,
            )?,
            vec![0, 1, 0, 1],
        )?;

        let file_id_idx = file_id_column_idx(&batch, FILE_ID_COLUMN_DEFAULT)?;
        let runs = split_by_file_id_runs(&batch, file_id_idx)?;
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].0, "f1");
        assert_eq!(runs[1].0, "f2");
        assert!(selection_vectors.contains_key("f1"));
        assert!(selection_vectors.contains_key("f2"));

        let mut stream = test_scan_stream(
            Arc::clone(&scan_plan),
            kernel_type,
            selection_vectors,
            Vec::new(),
            None,
        );

        let outputs = stream.batch_project(batch)?;
        assert_eq!(outputs.len(), 2);

        let out1 = outputs[0]
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        let out2 = outputs[1]
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        assert_eq!(out1.values(), &[10]);
        assert_eq!(out2.values(), &[21]);

        Ok(())
    }

    #[tokio::test]
    async fn test_poll_next_buffers_fanout_batches() -> TestResult {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let selection_vectors = selection_vectors_f1_f2();

        let batch = with_positions(
            value_and_file_id_batch(
                &[10, 11, 20, 21],
                &[Some("f1"), Some("f1"), Some("f2"), Some("f2")],
                false,
            )?,
            vec![0, 1, 0, 1],
        )?;

        let mut stream =
            test_scan_stream(scan_plan, kernel_type, selection_vectors, vec![batch], None);

        let batch1 = stream.next().await.transpose()?.expect("first batch");
        let batch2 = stream.next().await.transpose()?.expect("second batch");
        assert!(stream.next().await.is_none());

        let out1 = batch1
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        let out2 = batch2
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        assert_eq!(out1.values(), &[10]);
        assert_eq!(out2.values(), &[21]);

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_handles_interleaved_file_ids() -> TestResult {
        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let selection_vectors = selection_vectors_f1_f2();

        let batch = with_positions(
            value_and_file_id_batch(
                &[10, 20, 11, 21],
                &[Some("f1"), Some("f2"), Some("f1"), Some("f2")],
                false,
            )?,
            vec![0, 0, 1, 1],
        )?;

        let mut stream = test_scan_stream(
            Arc::clone(&scan_plan),
            kernel_type,
            selection_vectors,
            Vec::new(),
            None,
        );

        let outputs = stream.batch_project(batch)?;
        let kept: Vec<i32> = outputs
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<arrow::datatypes::Int32Type>()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect();

        assert_eq!(kept, vec![10, 21]);

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_handles_position_before_file_id() -> TestResult {
        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let batch = with_positions(
            value_and_file_id_batch(&[10, 11], &[Some("f1"), Some("f1")], false)?,
            vec![0, 1],
        )?
        .project(&[0, 2, 1])?;
        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::from([("f1".to_string(), vec![true, false])]),
            Vec::new(),
            None,
        );

        let outputs = stream.batch_project(batch)?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs[0]
                .column(0)
                .as_primitive::<arrow::datatypes::Int32Type>()
                .values(),
            &[10]
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_deletion_follows_physical_position_when_batches_arrive_out_of_order() -> TestResult
    {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let first = with_positions(
            value_and_file_id_batch(&[11], &[Some("f1")], false)?,
            vec![1],
        )?;
        let second = with_positions(
            value_and_file_id_batch(&[10], &[Some("f1")], false)?,
            vec![0],
        )?;
        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::from([("f1".to_string(), vec![true, false])]),
            vec![first, second],
            None,
        );

        let mut kept = Vec::new();
        while let Some(batch) = stream.next().await.transpose()? {
            kept.extend(
                batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int32Type>()
                    .values()
                    .iter()
                    .copied(),
            );
        }
        assert_eq!(kept, vec![10]);
        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_empty_batch_uses_contract_output_schema_without_metadata()
    -> TestResult {
        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let mut stream = test_scan_stream(
            Arc::clone(&scan_plan),
            kernel_type,
            HashMap::new(),
            Vec::new(),
            None,
        );
        let batches = stream.batch_project(RecordBatch::new_empty(Arc::clone(
            &scan_plan.contract.output_schema,
        )))?;
        let columns = batches[0].columns();

        assert_eq!(batches[0].schema(), scan_plan.contract.output_schema);
        assert_eq!(columns.len(), 1);
        assert_eq!(columns[0].data_type(), &DataType::Int32);
        assert!(columns[0].is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_empty_batch_uses_contract_output_schema_with_row_index()
    -> TestResult {
        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let scan_plan = retain_row_index(scan_plan, "row_ordinal");
        let mut stream = test_scan_stream(
            Arc::clone(&scan_plan),
            kernel_type,
            HashMap::new(),
            Vec::new(),
            None,
        );

        let batches = stream.batch_project(RecordBatch::new_empty(Arc::clone(
            &scan_plan.contract.output_schema,
        )))?;

        assert_eq!(batches[0].schema(), scan_plan.contract.output_schema);
        let schema = batches[0].schema();
        let row_ordinal = schema
            .column_with_name("row_ordinal")
            .expect("row ordinal column")
            .1;
        assert_eq!(row_ordinal.data_type(), &DataType::UInt64);
        assert_eq!(batches[0].num_rows(), 0);
        Ok(())
    }

    #[test]
    fn test_split_by_file_id_runs_invalid_type_returns_error() -> TestResult {
        use arrow::datatypes::{Field, Schema};
        use arrow_array::Int32Array;

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, false),
            Field::new(FILE_ID_COLUMN_DEFAULT, DataType::Int32, false),
        ]));

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
        )?;

        let file_id_idx = file_id_column_idx(&batch, FILE_ID_COLUMN_DEFAULT)?;
        let err = split_by_file_id_runs(&batch, file_id_idx).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("Dictionary<UInt16"));
        assert!(message.contains("Int32"));

        Ok(())
    }

    #[test]
    fn test_split_by_file_id_runs_null_file_id_returns_error() -> TestResult {
        let batch = value_and_file_id_batch(&[1, 2], &[Some("f1"), None], true)?;

        let file_id_idx = file_id_column_idx(&batch, FILE_ID_COLUMN_DEFAULT)?;
        let err = split_by_file_id_runs(&batch, file_id_idx).unwrap_err();
        assert!(err.to_string().contains("file id value must not be null"));

        Ok(())
    }

    #[test]
    fn test_split_by_file_id_runs_preserves_dictionary_key_mapping() -> TestResult {
        use arrow::datatypes::{Field, Schema};
        use arrow_array::{DictionaryArray, Int32Array, StringArray, UInt16Array};

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, false),
            Field::new(
                FILE_ID_COLUMN_DEFAULT,
                DataType::Dictionary(DataType::UInt16.into(), DataType::Utf8.into()),
                false,
            ),
        ]));

        // Dictionary keys intentionally start with key=1 to ensure run labels are taken from keys,
        // not from row indexes.
        let keys = UInt16Array::from(vec![Some(1), Some(1), Some(0), Some(0), Some(1)]);
        let values = StringArray::from(vec!["f0", "f1"]);
        let file_ids = DictionaryArray::new(keys, Arc::new(values));

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![10, 11, 20, 21, 12])),
                Arc::new(file_ids),
            ],
        )?;

        let file_id_idx = file_id_column_idx(&batch, FILE_ID_COLUMN_DEFAULT)?;
        let runs = split_by_file_id_runs(&batch, file_id_idx)?;
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0].0, "f1");
        assert_eq!(runs[1].0, "f0");
        assert_eq!(runs[2].0, "f1");

        let run0 = runs[0]
            .1
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        let run1 = runs[1]
            .1
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        let run2 = runs[2]
            .1
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        assert_eq!(run0.values(), &[10, 11]);
        assert_eq!(run1.values(), &[20, 21]);
        assert_eq!(run2.values(), &[12]);

        Ok(())
    }

    #[tokio::test]
    async fn test_poll_next_fanout_preserves_file_ids() -> TestResult {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let selection_vectors = selection_vectors_f1_f2();

        let batch = with_positions(
            value_and_file_id_batch(
                &[10, 11, 20, 21],
                &[Some("f1"), Some("f1"), Some("f2"), Some("f2")],
                false,
            )?,
            vec![0, 1, 0, 1],
        )?;

        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            selection_vectors,
            vec![batch],
            Some(FILE_ID_COLUMN_DEFAULT.to_string()),
        );

        let batch1 = stream.next().await.transpose()?.expect("first batch");
        let batch2 = stream.next().await.transpose()?.expect("second batch");
        assert!(stream.next().await.is_none());

        assert_eq!(batch1.num_columns(), 2);
        assert_eq!(batch2.num_columns(), 2);

        let file_id1 = batch1
            .column(1)
            .as_dictionary::<UInt16Type>()
            .downcast_dict::<StringArray>()
            .unwrap()
            .value(0)
            .to_string();
        let file_id2 = batch2
            .column(1)
            .as_dictionary::<UInt16Type>()
            .downcast_dict::<StringArray>()
            .unwrap()
            .value(0)
            .to_string();

        assert_eq!(file_id1, "f1");
        assert_eq!(file_id2, "f2");

        Ok(())
    }

    #[tokio::test]
    async fn test_poll_next_rematerializes_public_file_ids_across_batches() -> TestResult {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let first = value_and_file_id_batch(&[10, 11], &[Some("0"), Some("0")], false)?;
        let second = value_and_file_id_batch(&[12, 13], &[Some("0"), Some("0")], false)?;
        let public_file_id = "file:///table/very/long/path/part-00000.parquet";

        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::new(),
            vec![first, second],
            Some("file_id".to_string()),
        );
        stream.public_file_ids = Arc::new(
            [("0".to_string(), public_file_id.to_string())]
                .into_iter()
                .collect(),
        );

        let batch1 = stream.next().await.transpose()?.expect("first batch");
        let batch2 = stream.next().await.transpose()?.expect("second batch");
        assert!(stream.next().await.is_none());

        for batch in [batch1, batch2] {
            let file_id = batch
                .column_by_name("file_id")
                .expect("file_id column")
                .as_dictionary::<UInt16Type>()
                .downcast_dict::<StringArray>()
                .unwrap();
            assert_eq!(file_id.len(), 2);
            assert_eq!(file_id.value(0), public_file_id);
            assert_eq!(file_id.value(1), public_file_id);
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_dv_rejects_invalid_physical_positions_and_unknown_file() -> TestResult {
        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::from([("f1".to_string(), vec![true, false])]),
            Vec::new(),
            None,
        );
        stream.entries = Some(Arc::new(HashMap::from([(
            "f1".to_string(),
            DeletionVectorEntry {
                keep_mask: Some(vec![true, false]),
                row_count: Some(3),
            },
        )])));
        for position in [None, Some(-1), Some(3), Some(i64::MAX)] {
            let batch = with_positions(
                value_and_file_id_batch(&[10], &[Some("f1")], false)?,
                vec![position],
            )?;
            assert!(stream.batch_project(batch).is_err());
        }
        let unknown = with_positions(
            value_and_file_id_batch(&[10], &[Some("unknown")], false)?,
            vec![0],
        )?;
        assert!(stream.batch_project(unknown).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_with_runtime_filter_accepts_coalesced_input() -> TestResult {
        // A runtime file filter only skips whole files, so a scan with deletion vectors accepts
        // its Parquet filter, and the inputs that optimizer rules create, such as a merge of its
        // partitions.
        let table = open_fs_path(DV_TABLE_PATH);
        let predicates = Arc::new(std::sync::OnceLock::new());
        let provider = crate::delta_datafusion::table_provider::next::DeltaScan::builder()
            .with_log_store(table.log_store())
            .build()
            .await?
            .with_runtime_file_filter(Arc::clone(&predicates));
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");
        assert!(exec.has_deletion_vectors());

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(Arc::clone(&exec.input)));
        let scan = Arc::new(exec.clone()).replace_children(
            vec![coalesced],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;

        // Skip all files. The scan reads its rebuilt input and returns no rows.
        predicates
            .set(vec![datafusion::prelude::lit(false)])
            .unwrap();
        let batches = datafusion::physical_plan::collect(scan, session.task_ctx()).await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        Ok(())
    }

    /// Create a PartitionedFile with a specified range
    fn piece(path: &str, size: u64, range: Option<(i64, i64)>) -> PartitionedFile {
        let mut file = PartitionedFile::new(path.to_string(), size);
        file.range = range.map(|(start, end)| datafusion_datasource::FileRange { start, end });
        file
    }

    /// Wrapper around [`coalesce_file_ranges`] for testing: the path and byte
    /// range of each representative piece.
    fn coalesced_paths(pieces: &[PartitionedFile]) -> Option<Vec<(String, (u64, u64))>> {
        let refs: Vec<&PartitionedFile> = pieces.iter().collect();

        coalesce_file_ranges(&refs).map(|coalesced| {
            coalesced
                .into_iter()
                .map(|file| (file.object_meta.location.to_string(), file.range()))
                .collect()
        })
    }

    /// Pieces that tile their file are represented by the first of them,
    /// keeping the order the first piece of each file appeared in.
    #[test]
    fn test_coalesce_file_ranges_reassembles_tiling_pieces() {
        let pieces = vec![
            piece("a", 100, Some((0, 40))),
            piece("b", 60, Some((0, 60))),
            piece("a", 100, Some((40, 100))),
        ];
        assert_eq!(
            coalesced_paths(&pieces),
            Some(vec![("a".to_string(), (0, 40)), ("b".to_string(), (0, 60))])
        );
    }

    /// Coalescing file ranges should fail if any file is not fully covered
    #[test]
    fn test_coalesce_file_ranges_refuses_a_partial_file() {
        assert_eq!(coalesced_paths(&[piece("a", 100, Some((0, 40)))]), None);
        assert_eq!(
            coalesced_paths(&[
                piece("a", 100, Some((0, 40))),
                piece("a", 100, Some((60, 100))),
            ]),
            None
        );
        // A whole-file entry alongside pieces of the same file should also be rejected,
        // otherwise this would be read twice over.
        assert_eq!(
            coalesced_paths(&[piece("a", 100, None), piece("a", 100, Some((0, 100)))]),
            None
        );
    }

    /// `(path, size, byte range)` of one file in a test scan.
    type FileSpec<'a> = (&'a str, u64, Option<(i64, i64)>);

    /// A parquet scan over `groups`.
    fn parquet_scan(groups: &[&[FileSpec<'_>]]) -> Arc<dyn ExecutionPlan> {
        use datafusion::datasource::physical_plan::ParquetSource;
        use datafusion::execution::object_store::ObjectStoreUrl;
        use datafusion_datasource::TableSchema;
        use datafusion_datasource::file_groups::FileGroup;

        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let source = Arc::new(ParquetSource::new(TableSchema::from(schema)));
        let file_groups = groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|(path, size, range)| piece(path, *size, *range))
                    .collect::<FileGroup>()
            })
            .collect();
        let config = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
            .with_file_groups(file_groups)
            .build();
        DataSourceExec::from_data_source(config)
    }

    /// A pushed sort describes an arrangement of whole files: the same paths
    /// split into byte ranges, or regrouped, are a different arrangement.
    #[test]
    fn test_grouping_is_unchanged_compares_paths_and_ranges() {
        let whole = parquet_scan(&[&[("a", 100, None)], &[("b", 100, None)]]);
        let same = parquet_scan(&[&[("a", 100, None)], &[("b", 100, None)]]);
        let split = parquet_scan(&[
            &[("a", 100, Some((0, 50))), ("a", 100, Some((50, 100)))],
            &[("b", 100, None)],
        ]);
        let regrouped = parquet_scan(&[&[("a", 100, None), ("b", 100, None)]]);

        assert!(grouping_is_unchanged(&whole, &same));
        assert!(!grouping_is_unchanged(&whole, &split));
        assert!(!grouping_is_unchanged(&whole, &regrouped));
    }

    /// Wrappers that pass partitions through untouched do not hide the
    /// grouping. Any unknown wrappers are assumed to possibly change the grouping.
    #[test]
    fn test_grouping_is_unchanged_looks_through_pass_through_wrappers() {
        let scan = parquet_scan(&[&[("a", 100, None)], &[("b", 100, None)]]);
        let wrapped: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(Arc::clone(&scan)));
        let repartitioned: Arc<dyn ExecutionPlan> = Arc::new(
            RepartitionExec::try_new(Arc::clone(&scan), Partitioning::RoundRobinBatch(2)).unwrap(),
        );

        assert!(grouping_is_unchanged(&scan, &wrapped));
        assert!(!grouping_is_unchanged(&scan, &repartitioned));
    }
}
