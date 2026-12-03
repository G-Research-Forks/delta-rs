//! End-to-end tests of the Delta table provider with a per-file sort order
//! declared via `with_file_sort_order`.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Int64Type, TimestampMicrosecondType};
use arrow_array::{
    Array, Date32Array, Int32Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use datafusion::physical_plan::displayable;
use deltalake_core::DeltaTable;
use deltalake_core::delta_datafusion::{
    DeltaScanConfig, DeltaScanNext, FileSortColumn, create_session,
};
use deltalake_core::kernel::{DataType as DeltaDataType, PrimitiveType, StructField, StructType};
use deltalake_core::protocol::SaveMode;
use deltalake_test::TestResult;

/// Check the query returned all 400 rows in timestamp order.
fn assert_sorted_result(batches: &[RecordBatch]) {
    let timestamps: Vec<i64> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<TimestampMicrosecondType>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(timestamps.len(), 400);
    assert!(
        timestamps.windows(2).all(|pair| pair[0] <= pair[1]),
        "results are not sorted by timestamp"
    );
}

/// Collect `(column 0 as string, column 1 as i64)` sort keys from the result
/// batches. The partition column may be dictionary-encoded or a view array,
/// and a timestamp column casts to its microsecond value, so both are read
/// through a cast.
fn collect_string_i64_keys(
    batches: &[RecordBatch],
    string_column: usize,
    i64_column: usize,
) -> TestResult<Vec<(String, i64)>> {
    let mut keys = Vec::new();
    for batch in batches {
        let firsts = arrow_cast::cast(batch.column(string_column), &DataType::Utf8)?;
        let firsts = firsts.as_string::<i32>();
        let seconds = arrow_cast::cast(batch.column(i64_column), &DataType::Int64)?;
        let seconds = seconds.as_primitive::<Int64Type>();
        keys.extend(
            firsts
                .iter()
                .map(|value| value.unwrap().to_string())
                .zip(seconds.values().iter().copied()),
        );
    }
    Ok(keys)
}

/// Check `keys` come back in non-decreasing order.
fn assert_sorted<T: PartialOrd>(keys: &[T], order: &str) {
    assert!(
        keys.windows(2).all(|pair| pair[0] <= pair[1]),
        "results are not sorted by {order}"
    );
}

/// Register `table` as `test_table` with `file_sort_order` declared (none
/// when empty), apply the session `options`, and run `sql`: the rendered plan
/// and the result batches.
async fn run_query(
    table: &DeltaTable,
    file_sort_order: &[FileSortColumn],
    options: &[(&str, &str)],
    sql: &str,
) -> TestResult<(String, Vec<RecordBatch>)> {
    run_query_assuming(table, file_sort_order, options, sql, false).await
}

/// [`run_query`] with the no-overlap assertion optionally declared.
async fn run_query_assuming(
    table: &DeltaTable,
    file_sort_order: &[FileSortColumn],
    options: &[(&str, &str)],
    sql: &str,
    assume_no_overlap: bool,
) -> TestResult<(String, Vec<RecordBatch>)> {
    let ctx = create_session().into_inner();
    for (key, value) in options {
        ctx.sql(&format!("SET {key} = {value}")).await?;
    }
    let provider = table
        .table_provider()
        .with_file_sort_order(file_sort_order.iter().cloned())
        .with_assume_no_overlap_on_sort(assume_no_overlap)
        .await?;
    ctx.register_table("test_table", provider)?;

    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
    Ok((rendered, batches))
}

fn delta_write_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("value", DataType::Int64, false),
        Field::new("part", DataType::Utf8, false),
    ]))
}

fn delta_write_batch(part: &str, start: i64, len: i64) -> TestResult<RecordBatch> {
    let timestamps: Vec<i64> = (start..start + len).map(|s| s * 1_000_000).collect();
    let values: Vec<i64> = (start..start + len).collect();
    let parts: Vec<&str> = (0..len).map(|_| part).collect();
    Ok(RecordBatch::try_new(
        delta_write_schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from(timestamps)),
            Arc::new(Int64Array::from(values)),
            Arc::new(StringArray::from(parts)),
        ],
    )?)
}

/// Create a Delta table partitioned by "part": every file sorted by
/// timestamp, non-overlapping timestamp ranges within a partition,
/// overlapping ranges across partitions. The file count is uneven across
/// partitions so that grouping which ignores statistics always places
/// overlapping files in the same group.
async fn sorted_delta_table() -> TestResult<DeltaTable> {
    partitioned_delta_table(&[
        ("A", 0, 100),
        ("A", 100, 100),
        ("A", 200, 100),
        ("B", 50, 100),
    ])
    .await
}

/// Create a Delta table partitioned by "part" with one file per entry of
/// `writes`, each `(part, start, len)` sorted by timestamp.
async fn partitioned_delta_table(writes: &[(&str, i64, i64)]) -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                false,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "part".to_string(),
                DeltaDataType::Primitive(PrimitiveType::String),
                false,
            ),
        ])
        .with_partition_columns(vec!["part"])
        .await?;

    for &(part, start, len) in writes {
        table = table
            .write(vec![delta_write_batch(part, start, len)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), writes.len());
    Ok(table)
}

/// Querying a Delta table whose files are sorted by timestamp, with that
/// order declared on the table provider, should use the sort pushdown
/// optimization and avoid a full sort.
#[tokio::test]
async fn delta_table_sorted_scan_avoids_sort() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", value, part FROM test_table ORDER BY \"timestamp\"")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert_sorted_result(&batches);
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    Ok(())
}

/// A LIMIT on an ordered query needs no TopK sort when the file sort order is
/// declared: the fetch terminates the pre-ordered scan early instead.
#[tokio::test]
async fn delta_table_sort_order_limit_avoids_topk() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", value, part FROM test_table ORDER BY \"timestamp\" LIMIT 10")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec (TopK) in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("fetch=10"),
        "expected the limit to be pushed into the plan as fetch=10:\n{rendered}"
    );
    let timestamps = collect_timestamps(&batches);
    let expected: Vec<i64> = (0..10).map(|s| s * 1_000_000).collect();
    assert_eq!(
        timestamps, expected,
        "expected the 10 smallest timestamps in order"
    );
    Ok(())
}

/// When the query does not scan the declared sort column, the declared order
/// cannot be exposed and the query falls back to a full sort with correct
/// results.
#[tokio::test]
async fn delta_table_sort_order_degrades_without_sort_column() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT value FROM test_table ORDER BY value")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        rendered.contains("SortExec"),
        "expected SortExec in plan:\n{rendered}"
    );
    let values: Vec<i64> = batches
        .iter()
        .flat_map(|batch| batch.column(0).as_primitive::<Int64Type>().values().iter())
        .copied()
        .collect();
    assert_eq!(values.len(), 400);
    assert!(values.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

/// Declaring a sort order on a partition column or an unknown column is
/// rejected when building the provider.
#[tokio::test]
async fn delta_table_sort_order_validation() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let err = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("part")])
        .await
        .expect_err("partition column sort order should be rejected");
    assert!(err.to_string().contains("partition column"), "{err}");

    let err = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("missing")])
        .await
        .expect_err("unknown column sort order should be rejected");
    assert!(err.to_string().contains("does not exist"), "{err}");

    // A dotted name that does not resolve to a nested field is reported as a
    // plain unknown column, not as a nested field reference.
    let err = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("nested.field")])
        .await
        .expect_err("unknown dotted column sort order should be rejected");
    assert!(err.to_string().contains("does not exist"), "{err}");

    let struct_table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                false,
            ),
            StructField::new(
                "nested".to_string(),
                DeltaDataType::Struct(Box::new(StructType::try_new(vec![StructField::new(
                    "field".to_string(),
                    DeltaDataType::Primitive(PrimitiveType::Long),
                    true,
                )])?)),
                true,
            ),
        ])
        .await?;
    let err = struct_table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("nested.field")])
        .await
        .expect_err("nested field sort order should be rejected");
    assert!(err.to_string().contains("top-level"), "{err}");

    let err = table
        .table_provider()
        .with_file_sort_order([
            FileSortColumn::asc("timestamp"),
            FileSortColumn::asc("timestamp"),
        ])
        .await
        .expect_err("duplicate sort order column should be rejected");
    assert!(err.to_string().contains("more than once"), "{err}");
    Ok(())
}

/// Ordering by `[partition key, file sort order]` is satisfied without a
/// `SortExec`: `DeltaScanExec::try_pushdown_sort` regroups the files so each
/// group holds a single partition value (or a contiguous, non-overlapping run of
/// them) ordered by `timestamp`, and the groups are non-overlapping on
/// `[part, timestamp]` — so the `SortPreservingMergeExec` is rewritten to a
/// `ProgressiveEvalExec`.
#[tokio::test]
async fn delta_table_sort_order_partition_key_prefix_avoids_sort() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let (rendered, batches) = run_query(
        &table,
        &[FileSortColumn::asc("timestamp")],
        &[],
        "SELECT part, \"timestamp\", value FROM test_table ORDER BY part, \"timestamp\"",
    )
    .await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );

    let keys = collect_string_i64_keys(&batches, 0, 1)?;
    assert_eq!(keys.len(), 400);
    assert_sorted(&keys, "(part, timestamp)");
    Ok(())
}

/// With the DataFusion sort-pushdown optimizer disabled the scan is never
/// asked to regroup, and the query is answered through a plain `SortExec`.
#[tokio::test]
async fn delta_table_partition_prefix_with_sort_pushdown_disabled_keeps_sort() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let (rendered, batches) = run_query(
        &table,
        &[FileSortColumn::asc("timestamp")],
        &[("datafusion.optimizer.enable_sort_pushdown", "false")],
        "SELECT part, \"timestamp\", value FROM test_table ORDER BY part, \"timestamp\"",
    )
    .await?;

    assert!(
        rendered.contains("SortExec"),
        "expected SortExec in plan:\n{rendered}"
    );
    let keys = collect_string_i64_keys(&batches, 0, 1)?;
    assert_eq!(keys.len(), 400);
    assert_sorted(&keys, "(part, timestamp)");
    Ok(())
}

/// A partition column with a single value is described exactly by the
/// table-wide statistics on every execution partition: no subset of its rows
/// can have other bounds or a different null count. With the sort pushdown
/// disabled (or refused, as for column-mapped tables) the scan is not
/// regrouped, so `DeltaScanExec` still reports exact per-partition statistics
/// for `part`, while the per-partition `SortExec` keeps `SortPreservingMergeExec`
/// so all partitions sort in parallel.
#[tokio::test]
async fn delta_table_single_partition_value_reports_exact_stats_without_pushdown() -> TestResult<()>
{
    use datafusion::common::stats::Precision;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties as _};
    use deltalake_core::delta_datafusion::DeltaScanExec;

    fn find_delta_scan(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
        if plan.downcast_ref::<DeltaScanExec>().is_some() {
            return Some(Arc::clone(plan));
        }
        plan.children().into_iter().find_map(find_delta_scan)
    }

    let table = partitioned_delta_table(&[
        ("A", 0, 100),
        ("A", 100, 100),
        ("A", 200, 100),
        ("A", 300, 100),
    ])
    .await?;

    let ctx = create_session().into_inner();
    ctx.sql("SET datafusion.optimizer.enable_sort_pushdown = false")
        .await?;
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let plan = ctx
        .sql("SELECT part, \"timestamp\", value FROM test_table ORDER BY part, \"timestamp\"")
        .await?
        .create_physical_plan()
        .await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();

    assert!(
        rendered.contains("SortExec"),
        "expected per-partition SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec over SortExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("ProgressiveEvalExec"),
        "expected no ProgressiveEvalExec over SortExec in plan:\n{rendered}"
    );

    let scan = find_delta_scan(&plan).expect("expected DeltaScanExec in plan");
    let part_idx = scan.schema().index_of("part")?;
    let part_count = scan.output_partitioning().partition_count();
    assert!(part_count > 1, "expected multiple scan partitions");
    let stats_context = StatisticsContext::new();
    for partition_idx in 0..part_count {
        let stats = stats_context.compute(
            scan.as_ref(),
            &StatisticsArgs::new().with_partition(Some(partition_idx)),
        )?;
        let part_stats = &stats.column_statistics[part_idx];
        assert_eq!(part_stats.null_count, Precision::Exact(0));
        assert!(
            matches!(part_stats.min_value, Precision::Exact(_)),
            "expected exact min_value on partition {partition_idx}, got {:?}",
            part_stats.min_value
        );
        assert!(
            matches!(part_stats.max_value, Precision::Exact(_)),
            "expected exact max_value on partition {partition_idx}, got {:?}",
            part_stats.max_value
        );
        assert_eq!(part_stats.min_value, part_stats.max_value);
    }

    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
    let keys = collect_string_i64_keys(&batches, 0, 1)?;
    assert_eq!(keys.len(), 400);
    assert_sorted(&keys, "(part, timestamp)");
    Ok(())
}

/// When files overlap on the sort column *within* a partition, no regrouping
/// yields the requested `[part, timestamp]` ordering, so the pushdown must
/// refuse through the real optimizer pipeline and the `SortExec` must stay.
#[tokio::test]
async fn delta_table_partition_prefix_overlapping_files_keep_sort() -> TestResult<()> {
    let mut table = DeltaTable::new_in_memory()
        .write(vec![delta_write_batch("A", 0, 100)?])
        .with_partition_columns(vec!["part"])
        .with_save_mode(SaveMode::Append)
        .await?;
    // The second "A" file overlaps the first on timestamp.
    for (part, start) in [("A", 50), ("B", 0)] {
        table = table
            .write(vec![delta_write_batch(part, start, 100)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 3);

    let (rendered, batches) = run_query(
        &table,
        &[FileSortColumn::asc("timestamp")],
        &[],
        "SELECT part, \"timestamp\", value FROM test_table ORDER BY part, \"timestamp\"",
    )
    .await?;

    assert!(
        rendered.contains("SortExec"),
        "expected SortExec in plan:\n{rendered}"
    );

    let keys = collect_string_i64_keys(&batches, 0, 1)?;
    assert_eq!(keys.len(), 300);
    assert_sorted(&keys, "(part, timestamp)");
    Ok(())
}

/// Create a Delta table partitioned by ("part", "sub") with one file per
/// partition, so regrouping for `ORDER BY part, sub` must cut a file group at
/// every change of "part".
async fn two_partition_column_delta_table() -> TestResult<DeltaTable> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("value", DataType::Int64, false),
        Field::new("part", DataType::Utf8, false),
        Field::new("sub", DataType::Int64, false),
    ]));
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "part".to_string(),
                DeltaDataType::Primitive(PrimitiveType::String),
                false,
            ),
            StructField::new(
                "sub".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .with_partition_columns(vec!["part", "sub"])
        .await?;
    for (index, (part, sub)) in [("A", 1), ("B", 0), ("B", 1), ("C", 0)]
        .into_iter()
        .enumerate()
    {
        let start = index as i64 * 10;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(start..start + 5)),
                Arc::new(StringArray::from(vec![part; 5])),
                Arc::new(Int64Array::from(vec![sub; 5])),
            ],
        )?;
        table = table
            .write(vec![batch])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 4);
    Ok(table)
}

/// Run `ORDER BY part, sub` on the two-partition-column table with the given
/// target partition count and return the rendered plan and the collected
/// (part, sub) keys.
async fn query_two_partition_prefix(
    table: &DeltaTable,
    target_partitions: usize,
) -> TestResult<(String, Vec<(String, i64)>)> {
    let (rendered, batches) = run_query(
        table,
        &[FileSortColumn::asc("value")],
        &[(
            "datafusion.execution.target_partitions",
            &target_partitions.to_string(),
        )],
        "SELECT part, sub, value FROM test_table ORDER BY part, sub, value",
    )
    .await?;
    Ok((rendered, collect_string_i64_keys(&batches, 0, 1)?))
}

/// `pack_buckets` cuts a file group at every change of a leading partition
/// column so that neighbouring groups can be proven disjoint from their
/// statistics. A single target group has no neighbour, so it packs every
/// bucket together instead and `ORDER BY part, sub` is answered from one
/// ordered partition, with no `SortExec` and no merge above it.
#[tokio::test]
async fn delta_table_partition_prefix_single_target_group_avoids_sort() -> TestResult<()> {
    let table = two_partition_column_delta_table().await?;
    let (rendered, keys) = query_two_partition_prefix(&table, 1).await?;
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("1 group"),
        "expected every bucket packed into one group:\n{rendered}"
    );
    assert_eq!(keys.len(), 20);
    assert_sorted(&keys, "(part, sub)");
    Ok(())
}

/// With a multi-partition input the sort above the scan is a per-partition
/// sort under a `SortPreservingMergeExec`, which merges however many sorted
/// partitions it is given - so regrouping into *more* groups than the target
/// (three leading-key runs against a target of two) is sound, and the query
/// is still answered without a `SortExec`.
#[tokio::test]
async fn delta_table_partition_prefix_exceeding_multi_partition_target_avoids_sort()
-> TestResult<()> {
    let table = two_partition_column_delta_table().await?;
    let (rendered, keys) = query_two_partition_prefix(&table, 2).await?;
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert_eq!(keys.len(), 20);
    assert_sorted(&keys, "(part, sub)");
    Ok(())
}

/// Cutting a group at every change of a leading partition column is only
/// attempted while it fits the group budget. A table with more distinct
/// leading values than the budget allows is packed by file count instead. The
/// packed groups publish no partition statistics, but they are still
/// consecutive runs of key-ordered buckets, which the scan declares, so the
/// `SortPreservingMergeExec` above them is still replaced by a concatenation.
#[tokio::test]
async fn delta_table_partition_prefix_beyond_group_budget_concatenates_packed_groups()
-> TestResult<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("value", DataType::Int64, false),
        Field::new("part", DataType::Utf8, false),
        Field::new("sub", DataType::Int64, false),
    ]));
    // 65 leading values exceed group_budget(2) = 64; one file per value.
    let parts = 65;
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(0..parts)),
            Arc::new(StringArray::from(
                (0..parts).map(|i| format!("p{i:03}")).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(vec![0; parts as usize])),
        ],
    )?;
    let table = DeltaTable::new_in_memory()
        .write(vec![batch])
        .with_partition_columns(vec!["part", "sub"])
        .with_save_mode(SaveMode::Append)
        .await?;
    assert_eq!(table.snapshot()?.log_data().num_files(), parts as usize);

    let (rendered, keys) = query_two_partition_prefix(&table, 2).await?;
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec over packed groups:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected the packed groups to be concatenated:\n{rendered}"
    );
    assert_eq!(keys.len(), parts as usize);
    assert_sorted(&keys, "(part, sub)");
    Ok(())
}

// --- Multi-column sort order ---

/// Each timestamp appears once per object id, so ties on the leading sort
/// column make the secondary column meaningful.
const OBJECTS_PER_TIMESTAMP: i64 = 4;

fn multi_sort_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("object_id", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ]))
}

/// Batch covering `len` timestamps starting at `start` seconds, with
/// [`OBJECTS_PER_TIMESTAMP`] rows per timestamp, sorted by
/// (timestamp, object_id).
fn multi_sort_batch(start: i64, len: i64) -> TestResult<RecordBatch> {
    let rows = (len * OBJECTS_PER_TIMESTAMP) as usize;
    let mut timestamps = Vec::with_capacity(rows);
    let mut object_ids = Vec::with_capacity(rows);
    let mut values = Vec::with_capacity(rows);
    for ts in start..start + len {
        for object_id in 0..OBJECTS_PER_TIMESTAMP {
            timestamps.push(ts * 1_000_000);
            object_ids.push(object_id);
            values.push(ts * OBJECTS_PER_TIMESTAMP + object_id);
        }
    }
    Ok(RecordBatch::try_new(
        multi_sort_schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from(timestamps)),
            Arc::new(Int64Array::from(object_ids)),
            Arc::new(Int64Array::from(values)),
        ],
    )?)
}

/// Create a Delta table whose files are all sorted by (timestamp, object_id),
/// with non-overlapping timestamp ranges across files.
async fn multi_sorted_delta_table() -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                false,
            ),
            StructField::new(
                "object_id".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    for start in [0, 50, 100, 150] {
        table = table
            .write(vec![multi_sort_batch(start, 50)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 4);
    Ok(table)
}

/// A multi-column sort order declared on the provider satisfies an ORDER BY
/// over the same columns without a `SortExec`, and the streamed rows are in
/// (timestamp, object_id) order — the secondary column ordering is exercised
/// by the repeated timestamps within each file. The files are mutually
/// non-overlapping, so the merge is replaced by a `ProgressiveEvalExec`
/// concatenation.
#[tokio::test]
async fn delta_table_multi_column_sort_order_avoids_sort() -> TestResult<()> {
    let table = multi_sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([
            FileSortColumn::asc("timestamp"),
            FileSortColumn::asc("object_id"),
        ])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql(
            "SELECT \"timestamp\", object_id, value FROM test_table \
             ORDER BY \"timestamp\", object_id",
        )
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );

    let mut keys: Vec<(i64, i64)> = Vec::new();
    for batch in &batches {
        let timestamps = batch
            .column(0)
            .as_primitive::<TimestampMicrosecondType>()
            .values();
        let object_ids = batch.column(1).as_primitive::<Int64Type>().values();
        keys.extend(timestamps.iter().copied().zip(object_ids.iter().copied()));
    }
    assert_eq!(keys.len(), (4 * 50 * OBJECTS_PER_TIMESTAMP) as usize);
    assert!(
        keys.windows(2).all(|pair| pair[0] <= pair[1]),
        "results are not sorted by (timestamp, object_id)"
    );
    Ok(())
}

/// Batch sorted by (t, object_id) covering `t_start..=t_end` (inclusive, so
/// adjacent files can share a boundary value) with one row per (t, id) for
/// the given ids. The first sort column is an integer: delta-rs pads
/// timestamp max statistics up to the next millisecond, so an exactly equal
/// boundary is only provable from statistics for non-timestamp columns.
fn shared_boundary_batch(t_start: i64, t_end: i64, ids: &[i64]) -> TestResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("t", DataType::Int64, false),
        Field::new("object_id", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ]));
    let mut ts = Vec::new();
    let mut object_ids = Vec::new();
    let mut values = Vec::new();
    for t in t_start..=t_end {
        for &id in ids {
            ts.push(t);
            object_ids.push(id);
            values.push(t * 100 + id);
        }
    }
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(Int64Array::from(object_ids)),
            Arc::new(Int64Array::from(values)),
        ],
    )?)
}

/// Create a table of two files sorted by (t, object_id) that share the
/// boundary value t = 100: the first file holds object ids {0, 1} and the
/// second ids {2, 3}, so at the boundary the files are ordered only by
/// virtue of the second sort column.
async fn shared_boundary_delta_table() -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "t".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "object_id".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    for (t_start, t_end, ids) in [(0i64, 100i64, [0i64, 1]), (100, 200, [2, 3])] {
        table = table
            .write(vec![shared_boundary_batch(t_start, t_end, &ids)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 2);
    Ok(table)
}

/// Two files share the boundary value of the first sort column, so it alone
/// cannot prove the scan partitions ordered; the disjoint object-id ranges
/// can. The equal-boundary check falls through to the second sort column and
/// the merge is still replaced by the `ProgressiveEvalExec` concatenation.
#[tokio::test]
async fn delta_table_shared_boundary_value_ordered_by_second_column() -> TestResult<()> {
    let table = shared_boundary_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("t"), FileSortColumn::asc("object_id")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT t, object_id, value FROM test_table ORDER BY t, object_id")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );

    let mut keys: Vec<(i64, i64)> = Vec::new();
    for batch in &batches {
        let ts = batch.column(0).as_primitive::<Int64Type>().values();
        let object_ids = batch.column(1).as_primitive::<Int64Type>().values();
        keys.extend(ts.iter().copied().zip(object_ids.iter().copied()));
    }
    // Two files x 101 values of t x 2 object ids.
    assert_eq!(keys.len(), 2 * 101 * 2);
    assert!(
        keys.windows(2).all(|pair| pair[0] <= pair[1]),
        "results are not sorted by (t, object_id)"
    );
    Ok(())
}

/// An ORDER BY over a prefix of the declared multi-column sort order is
/// satisfied by the declared ordering without a `SortExec`, and the
/// non-overlapping files allow the `ProgressiveEvalExec` concatenation.
#[tokio::test]
async fn delta_table_sort_order_prefix_query_avoids_sort() -> TestResult<()> {
    let table = multi_sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([
            FileSortColumn::asc("timestamp"),
            FileSortColumn::asc("object_id"),
        ])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", object_id, value FROM test_table ORDER BY \"timestamp\"")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );
    let timestamps = collect_timestamps(&batches);
    assert_eq!(timestamps.len(), (4 * 50 * OBJECTS_PER_TIMESTAMP) as usize);
    assert!(
        timestamps.windows(2).all(|pair| pair[0] <= pair[1]),
        "results are not sorted by timestamp"
    );
    Ok(())
}

// --- Descending sort order ---

fn desc_write_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("value", DataType::Int64, false),
    ]))
}

/// Batch covering `[start, start + len)` seconds with rows in *descending*
/// timestamp order.
fn desc_write_batch(start: i64, len: i64) -> TestResult<RecordBatch> {
    let timestamps: Vec<i64> = (start..start + len).rev().map(|s| s * 1_000_000).collect();
    let values: Vec<i64> = (start..start + len).rev().collect();
    Ok(RecordBatch::try_new(
        desc_write_schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from(timestamps)),
            Arc::new(Int64Array::from(values)),
        ],
    )?)
}

/// Create a Delta table whose files are all sorted by timestamp *descending*,
/// with non-overlapping timestamp ranges across files.
async fn desc_sorted_delta_table() -> TestResult<DeltaTable> {
    desc_delta_table(&[(300, 100), (200, 100), (100, 100), (0, 100)]).await
}

/// Create an unpartitioned Delta table with one file per entry of `writes`,
/// each `(start, len)` sorted by timestamp *descending*.
async fn desc_delta_table(writes: &[(i64, i64)]) -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                false,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    for &(start, len) in writes {
        table = table
            .write(vec![desc_write_batch(start, len)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), writes.len());
    Ok(table)
}

fn collect_timestamps(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<TimestampMicrosecondType>()
                .values()
                .iter()
                .copied()
        })
        .collect()
}

/// A descending sort order declared on the provider satisfies a matching
/// `ORDER BY ... DESC` without a `SortExec`. The files are mutually
/// non-overlapping, so the merge is further replaced by a
/// `ProgressiveEvalExec` concatenation.
#[tokio::test]
async fn delta_table_descending_sort_order_avoids_sort() -> TestResult<()> {
    let table = desc_sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::desc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\" DESC")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );
    let timestamps = collect_timestamps(&batches);
    assert_eq!(timestamps.len(), 400);
    assert!(
        timestamps.windows(2).all(|pair| pair[0] >= pair[1]),
        "results are not sorted by timestamp descending"
    );
    Ok(())
}

/// An ascending query over a table declared as descending cannot use the
/// declared order as it stands and keeps a full sort, with correct results.
/// The request is still handed down to the parquet scan, which answers
/// `Inexact` and records the ordering it was asked to approximate, so the
/// opener can reorder each file's row groups by their statistics.
#[tokio::test]
async fn delta_table_descending_sort_order_degrades_for_ascending_query() -> TestResult<()> {
    let table = desc_sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::desc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\"")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        rendered.contains("SortExec"),
        "expected SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("sort_order_for_reorder=[timestamp@0 ASC NULLS LAST]"),
        "expected the request to reach the parquet scan:\n{rendered}"
    );
    let timestamps = collect_timestamps(&batches);
    assert_eq!(timestamps.len(), 400);
    assert!(
        timestamps.windows(2).all(|pair| pair[0] <= pair[1]),
        "results are not sorted by timestamp ascending"
    );
    Ok(())
}

/// Two descending files whose timestamp ranges overlap: `[50, 100]` and
/// `[40, 60]`. In descending order the first file starts at 100 and ends at
/// 50, and the second starts at 60 - inside the first - so they cannot share
/// a group. Judged on the raw minimum and maximum instead, the second file
/// would appear to start after the first one ends, and a single group reading
/// them back to back would emit 100..50 followed by 60..40 as if sorted.
#[tokio::test]
async fn delta_table_descending_overlapping_files_keep_order() -> TestResult<()> {
    let table = desc_delta_table(&[(50, 51), (40, 21)]).await?;

    let (rendered, batches) = run_query(
        &table,
        &[FileSortColumn::desc("timestamp")],
        &[("datafusion.execution.target_partitions", "1")],
        "SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\" DESC",
    )
    .await?;

    assert!(
        rendered.contains("2 groups"),
        "expected the overlapping files to land in separate groups:\n{rendered}"
    );
    let timestamps = collect_timestamps(&batches);
    assert_eq!(timestamps.len(), 72);
    assert!(
        timestamps.windows(2).all(|pair| pair[0] >= pair[1]),
        "results are not sorted by timestamp descending:\n{rendered}"
    );
    Ok(())
}

/// `ORDER BY ... DESC LIMIT n` against an ascending declaration is where the
/// delegated reverse scan pays off: `DeltaScanExec` cannot serve the reversed
/// ordering itself, so it offers it to the parquet scan, which reads each
/// file's row groups from the end and lets the TopK sort above converge
/// early. The sort must stay - the scan only promises `Inexact` - and the
/// answer must be the same as a full sort's.
#[tokio::test]
async fn delta_table_reversed_limit_query_reads_row_groups_backwards() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let (rendered, batches) = run_query(
        &table,
        &[FileSortColumn::asc("timestamp")],
        &[],
        "SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\" DESC LIMIT 5",
    )
    .await?;

    assert!(
        rendered.contains("SortExec"),
        "expected the TopK sort to stay in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("reverse_row_groups=true"),
        "expected the reversed request to reach the parquet scan:\n{rendered}"
    );

    let timestamps = collect_timestamps(&batches);
    let expected: Vec<i64> = (295..300).rev().map(|s| s * 1_000_000).collect();
    assert_eq!(timestamps, expected);
    Ok(())
}

// --- Overlapping file ranges ---

/// Batch with the given timestamps (in seconds, must be sorted ascending) and
/// matching values, using the unpartitioned two-column schema.
fn timestamps_batch(seconds: Vec<i64>) -> TestResult<RecordBatch> {
    let timestamps: Vec<i64> = seconds.iter().map(|s| s * 1_000_000).collect();
    Ok(RecordBatch::try_new(
        desc_write_schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from(timestamps)),
            Arc::new(Int64Array::from(seconds)),
        ],
    )?)
}

/// Create an unpartitioned Delta table with one file per entry of `files`,
/// each file sorted by timestamp ascending. The timestamp ranges of the files
/// are free to overlap.
async fn overlapping_delta_table(files: Vec<Vec<i64>>) -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                false,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    let expected_files = files.len();
    for seconds in files {
        table = table
            .write(vec![timestamps_batch(seconds)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), expected_files);
    Ok(table)
}

/// Four files where each file's timestamp range overlaps the start of the
/// next one: [0, 110), [100, 210), [200, 310), [300, 410).
fn chain_overlapping_files() -> Vec<Vec<i64>> {
    [0i64, 100, 200, 300]
        .into_iter()
        .map(|start| (start..start + 110).collect())
        .collect()
}

/// Run `ORDER BY timestamp` with the given target partition count and return
/// the rendered plan and the collected timestamps.
async fn query_sorted_with_target_partitions(
    table: &DeltaTable,
    target_partitions: usize,
) -> TestResult<(String, Vec<i64>)> {
    query_sorted_with_session_options(
        table,
        &[(
            "datafusion.execution.target_partitions",
            &target_partitions.to_string(),
        )],
    )
    .await
}

/// Run `ORDER BY timestamp` with the given session options applied and return
/// the rendered plan and the collected timestamps.
async fn query_sorted_with_session_options(
    table: &DeltaTable,
    options: &[(&str, &str)],
) -> TestResult<(String, Vec<i64>)> {
    query_sorted_assuming(table, options, false).await
}

/// [`query_sorted_with_session_options`] with the no-overlap assertion
/// optionally declared.
async fn query_sorted_assuming(
    table: &DeltaTable,
    options: &[(&str, &str)],
    assume_no_overlap: bool,
) -> TestResult<(String, Vec<i64>)> {
    let (rendered, batches) = run_query_assuming(
        table,
        &[FileSortColumn::asc("timestamp")],
        options,
        "SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\"",
        assume_no_overlap,
    )
    .await?;
    Ok((rendered, collect_timestamps(&batches)))
}

/// With chain-overlapping files and more than one target partition, the
/// statistics-based grouping interleaves the files into two groups whose
/// members are non-overlapping, so the declared order is preserved and no
/// `SortExec` is needed.
#[tokio::test]
async fn delta_table_chain_overlapping_files_avoid_sort() -> TestResult<()> {
    let table = overlapping_delta_table(chain_overlapping_files()).await?;
    let (rendered, timestamps) = query_sorted_with_target_partitions(&table, 2).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("2 groups"),
        "expected the files to be split into 2 groups:\n{rendered}"
    );
    assert_eq!(timestamps.len(), 440);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

/// With a single target partition, chain-overlapping files cannot form one
/// ordered group; the grouping overflows the target and still produces two
/// non-overlapping groups, so the sort is still avoided.
#[tokio::test]
async fn delta_table_chain_overlapping_files_single_target_partition() -> TestResult<()> {
    let table = overlapping_delta_table(chain_overlapping_files()).await?;
    let (rendered, timestamps) = query_sorted_with_target_partitions(&table, 1).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("2 groups"),
        "expected the files to be split into 2 groups:\n{rendered}"
    );
    assert_eq!(timestamps.len(), 440);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

/// When every file overlaps every other file and there are more files than
/// target partitions, no file can share a group with any other: the grouping
/// degrades to one group per file. The declared order is still preserved (a
/// single sorted file per group) so the sort is avoided, at the cost of more
/// scan partitions than requested.
#[tokio::test]
async fn delta_table_fully_overlapping_files_one_group_per_file() -> TestResult<()> {
    // File i holds timestamps i, i + 4, i + 8, ...: every file spans almost
    // the entire [0, 400) range, so all files overlap each other.
    let files: Vec<Vec<i64>> = (0i64..4)
        .map(|file| (0..100).map(|row| row * 4 + file).collect())
        .collect();
    let table = overlapping_delta_table(files).await?;
    let (rendered, timestamps) = query_sorted_with_target_partitions(&table, 2).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("4 groups"),
        "expected one group per file:\n{rendered}"
    );
    assert_eq!(timestamps.len(), 400);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

/// When overlapping files would need more groups than the cap of
/// `max(64, 2 * target_partitions)` allows, the statistics-based grouping is
/// abandoned: the scan uses the default grouping, DataFusion drops the
/// unprovable ordering, and the query falls back to a full sort with correct
/// results.
#[tokio::test]
async fn delta_table_overlapping_files_beyond_group_cap_fall_back() -> TestResult<()> {
    // 65 mutually overlapping two-row files: file i covers [i, 1000 + i].
    // With target_partitions = 1 the cap is max(64, 2) = 64, and mutual
    // overlap would require one group per file (65).
    let files: Vec<Vec<i64>> = (0i64..65).map(|i| vec![i, 1_000 + i]).collect();
    let table = overlapping_delta_table(files).await?;
    let (rendered, timestamps) = query_sorted_with_target_partitions(&table, 1).await?;

    assert!(
        rendered.contains("SortExec"),
        "expected SortExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("65 groups"),
        "expected the grouping to fall back below one group per file:\n{rendered}"
    );
    assert_eq!(timestamps.len(), 130);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

// --- More target partitions than files ---
//
// With fewer files than target partitions, DataFusion has two
// independent mechanisms for raising the scan's partition count to the
// target, and each one would defeat the `ProgressiveEvalExec` optimization:
//
// - `enable_round_robin_repartition` inserts a round-robin `RepartitionExec`
//   above a scan that benefits from input partitioning.
//   `RepartitionExec` marks all column statistics inexact, so
//   `ProgressiveEvalRule` bails.
//   `DeltaScanExec::benefits_from_input_partitioning` opts out of this
//   when the scan declares an output ordering.
// - `repartition_file_scans` splits single-file groups into byte ranges at
//   the source. Each range carries the whole file's statistics, so
//   partitions reading ranges of the same file have overlapping min/max and
//   `ProgressiveEvalRule` bails. Keeping the `ProgressiveEvalExec`
//   optimization requires disabling this option.

/// Session options simulating large production workloads on a many-core machine:
/// more target partitions than the table has files, and a batch size small enough
/// that the row-count statistics make repartitioning look beneficial.
const MANY_CORE_OPTIONS: &[(&str, &str)] = &[
    ("datafusion.execution.target_partitions", "8"),
    ("datafusion.execution.batch_size", "10"),
];

/// Two non-overlapping sorted files of 100 rows each.
fn two_non_overlapping_files() -> Vec<Vec<i64>> {
    vec![(0..100).collect(), (100..200).collect()]
}

/// With default optimizer options, `repartition_file_scans` splits the
/// scan's single-file groups into byte ranges to reach the target partition
/// count, and the `SortPreservingMergeExec` remains.
#[tokio::test]
async fn delta_table_more_target_partitions_than_files_file_split_defeats_progressive_eval()
-> TestResult<()> {
    let table = overlapping_delta_table(two_non_overlapping_files()).await?;
    let (rendered, timestamps) =
        query_sorted_with_session_options(&table, MANY_CORE_OPTIONS).await?;

    assert!(
        rendered.contains("8 groups"),
        "expected the files to be split into 8 byte-range groups:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("ProgressiveEvalExec"),
        "expected no ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert_eq!(timestamps.len(), 200);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

/// With `repartition_file_scans` disabled, the scan keeps fewer partitions
/// than the target: no round-robin `RepartitionExec` is inserted above it
/// (the scan does not benefit from input partitioning), the scan partitions
/// stay non-overlapping, and the merge is replaced by `ProgressiveEvalExec`.
#[tokio::test]
async fn delta_table_more_target_partitions_than_files_uses_progressive_eval() -> TestResult<()> {
    let table = overlapping_delta_table(two_non_overlapping_files()).await?;
    let options: Vec<(&str, &str)> = MANY_CORE_OPTIONS
        .iter()
        .copied()
        .chain([("datafusion.optimizer.repartition_file_scans", "false")])
        .collect();
    let (rendered, timestamps) = query_sorted_with_session_options(&table, &options).await?;

    assert!(
        !rendered.contains("RepartitionExec"),
        "expected no RepartitionExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("2 groups"),
        "expected the file groups to stay intact:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert_eq!(timestamps.len(), 200);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

/// Without a declared sort order there are no ordering claims to protect, so
/// the scan keeps the default behaviour and benefits from input partitioning:
/// a round-robin `RepartitionExec` raises the scan's parallelism to the
/// target partition count.
#[tokio::test]
async fn delta_table_unordered_scan_gets_round_robin_repartition() -> TestResult<()> {
    let table = overlapping_delta_table(two_non_overlapping_files()).await?;

    let ctx = create_session().into_inner();
    for (key, value) in MANY_CORE_OPTIONS
        .iter()
        .copied()
        .chain([("datafusion.optimizer.repartition_file_scans", "false")])
    {
        ctx.sql(&format!("SET {key} = {value}")).await?;
    }
    let provider = table.table_provider().await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\"")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        rendered.contains("RoundRobinBatch"),
        "expected round-robin RepartitionExec in plan:\n{rendered}"
    );

    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
    let timestamps = collect_timestamps(&batches);
    assert_eq!(timestamps.len(), 200);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

// --- Nullable sort column ---

/// A batch over the nullable-timestamp schema: the given seconds ascending,
/// followed by `nulls` null timestamps (nulls last).
fn nullable_batch(seconds: Vec<i64>, nulls: usize) -> TestResult<RecordBatch> {
    let mut timestamps: Vec<Option<i64>> = seconds.iter().map(|s| Some(s * 1_000_000)).collect();
    let mut values: Vec<i64> = seconds;
    for i in 0..nulls {
        timestamps.push(None);
        values.push(-(i as i64) - 1);
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
        Field::new("value", DataType::Int64, false),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(TimestampMicrosecondArray::from(timestamps)),
            Arc::new(Int64Array::from(values)),
        ],
    )?)
}

/// Create a table with a nullable timestamp column and two files, each
/// internally sorted ascending with one null last, with non-overlapping
/// non-null ranges. Reading the files back-to-back would put the first file's
/// null before the second file's values.
async fn nullable_sorted_delta_table() -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                true,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    for start in [0i64, 100] {
        table = table
            .write(vec![nullable_batch((start..start + 100).collect(), 1)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 2);
    Ok(table)
}

/// Run `ORDER BY timestamp` (ascending nulls last) against the nullable table
/// with the given target partition count and return the rendered plan and the
/// collected (nullable) timestamps.
async fn query_nullable_sorted(
    table: &DeltaTable,
    target_partitions: usize,
) -> TestResult<(String, Vec<Option<i64>>)> {
    query_nullable_sorted_assuming(table, target_partitions, false).await
}

/// [`query_nullable_sorted`] with the no-overlap assertion optionally declared.
async fn query_nullable_sorted_assuming(
    table: &DeltaTable,
    target_partitions: usize,
    assume_no_overlap: bool,
) -> TestResult<(String, Vec<Option<i64>>)> {
    let ctx = create_session().into_inner();
    ctx.sql(&format!(
        "SET datafusion.execution.target_partitions = {target_partitions}"
    ))
    .await?;
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .with_assume_no_overlap_on_sort(assume_no_overlap)
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\"")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
    let timestamps = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<TimestampMicrosecondType>()
                .iter()
        })
        .collect();
    Ok((rendered, timestamps))
}

/// Check the nullable query returned all 202 rows ascending with the two
/// nulls at the end (the ORDER BY default of ascending nulls last).
fn assert_sorted_nulls_last(timestamps: &[Option<i64>]) {
    assert_eq!(timestamps.len(), 202);
    assert_eq!(timestamps.iter().filter(|ts| ts.is_none()).count(), 2);
    let keys: Vec<(bool, Option<i64>)> = timestamps.iter().map(|ts| (ts.is_none(), *ts)).collect();
    assert!(
        keys.windows(2).all(|pair| pair[0] <= pair[1]),
        "results are not sorted ascending nulls last: {timestamps:?}"
    );
}

/// When several files containing nulls in the sort column share a scan
/// partition, the declared ordering cannot be used: nulls sort at one end of
/// *each file*, so concatenating files ordered by min/max interleaves the
/// nulls into the middle of the stream, which min/max statistics cannot
/// detect. The query must fall back to a full sort.
#[tokio::test]
async fn delta_table_sort_order_with_nulls_degrades() -> TestResult<()> {
    let table = nullable_sorted_delta_table().await?;
    // A single target partition forces both files into one group.
    let (rendered, timestamps) = query_nullable_sorted(&table, 1).await?;

    assert!(
        rendered.contains("SortExec"),
        "expected SortExec in plan:\n{rendered}"
    );
    assert_sorted_nulls_last(&timestamps);
    Ok(())
}

/// With one file per scan partition, each partition upholds the declared
/// ordering even though the sort column contains nulls (nulls last within a
/// single sorted file), so the merge can still replace the full sort.
#[tokio::test]
async fn delta_table_sort_order_with_nulls_single_file_groups_avoids_sort() -> TestResult<()> {
    let table = nullable_sorted_delta_table().await?;
    let (rendered, timestamps) = query_nullable_sorted(&table, 2).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert_sorted_nulls_last(&timestamps);
    Ok(())
}

/// Create a table like [`nullable_sorted_delta_table`] but with the nulls
/// confined to the second (last) file.
async fn nulls_in_last_file_delta_table() -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                true,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    for (start, nulls) in [(0i64, 0usize), (100, 2)] {
        table = table
            .write(vec![nullable_batch((start..start + 100).collect(), nulls)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 2);
    Ok(table)
}

/// Every file scan under a `ProgressiveEvalExec` concatenation must stay
/// order-sensitive so DataFusion's file-stream work stealing cannot hand a
/// partition's files to a sibling stream and break the partition boundaries.
/// The check needs a multi-threaded runtime: on one thread the first partition
/// drains the shared queue before the second starts, and the result is ordered
/// by accident.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delta_table_progressive_eval_pins_files_to_partitions() -> TestResult<()> {
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion_datasource::file_scan_config::FileScanConfig;
    use datafusion_datasource::source::DataSourceExec;

    fn file_scan_preserves_order(plan: &Arc<dyn ExecutionPlan>) -> Option<bool> {
        if let Some(scan) = plan.downcast_ref::<DataSourceExec>() {
            let config = scan
                .data_source()
                .as_ref()
                .downcast_ref::<FileScanConfig>()?;
            return Some(config.preserve_order);
        }
        plan.children()
            .into_iter()
            .find_map(file_scan_preserves_order)
    }

    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                true,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;
    // Write with a single target partition so each 50,000-row file stays
    // internally sorted rather than being chunked across worker threads.
    let write_ctx = create_session().into_inner();
    write_ctx
        .sql("SET datafusion.execution.target_partitions = 1")
        .await?;
    let write_session: Arc<dyn datafusion::catalog::Session> = Arc::new(write_ctx.state());
    // Files large enough for the streams to interleave across two 2-file partitions.
    for start in [0i64, 50_000, 100_000, 150_000] {
        table = table
            .write(vec![nullable_batch((start..start + 50_000).collect(), 0)?])
            .with_session_state(Arc::clone(&write_session))
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 4);

    for _ in 0..5 {
        let ctx = create_session().into_inner();
        for (key, value) in [
            ("datafusion.execution.target_partitions", "2"),
            // Byte-range splitting to even out group sizes would move part of
            // a file into a neighbouring group, depending on the exact file
            // sizes, and the rule would then rightly refuse the concatenation.
            ("datafusion.optimizer.repartition_file_scans", "false"),
        ] {
            ctx.sql(&format!("SET {key} = {value}")).await?;
        }
        let provider = table
            .table_provider()
            .with_file_sort_order([FileSortColumn::asc("timestamp")])
            .await?;
        ctx.register_table("test_table", provider)?;

        let plan = ctx
            .sql("SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\"")
            .await?
            .create_physical_plan()
            .await?;
        let rendered = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            !rendered.contains("SortExec"),
            "expected no SortExec in plan:\n{rendered}"
        );
        assert!(
            rendered.contains("ProgressiveEvalExec"),
            "expected ProgressiveEvalExec in plan:\n{rendered}"
        );
        assert_eq!(
            file_scan_preserves_order(&plan),
            Some(true),
            "expected the file scan under the concatenation to be order-sensitive:\n{rendered}"
        );

        let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
        let timestamps = collect_timestamps(&batches);
        assert_eq!(timestamps.len(), 200_000);
        if let Some(pos) = timestamps.windows(2).position(|pair| pair[0] > pair[1]) {
            panic!(
                "results are not sorted at index {pos}: {} > {}\nplan:\n{rendered}",
                timestamps[pos] / 1_000_000,
                timestamps[pos + 1] / 1_000_000,
            );
        }
    }
    Ok(())
}

/// Nulls in the sort column are compatible with the `ProgressiveEvalExec`
/// concatenation when they are confined to the last partition of an
/// ascending nulls-last ordering: every partition boundary is still provably
/// ordered.
#[tokio::test]
async fn delta_table_nulls_in_last_partition_use_progressive_eval() -> TestResult<()> {
    let table = nulls_in_last_file_delta_table().await?;
    let (rendered, timestamps) = query_nullable_sorted(&table, 2).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert_sorted_nulls_last(&timestamps);
    Ok(())
}

/// Batch over (t: not-null Long, object_id: nullable Long), pre-sorted by
/// (t ASC, object_id ASC NULLS LAST).
fn t_id_batch(rows: &[(i64, Option<i64>)]) -> TestResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("t", DataType::Int64, false),
        Field::new("object_id", DataType::Int64, true),
    ]));
    let ts: Vec<i64> = rows.iter().map(|(t, _)| *t).collect();
    let ids: Vec<Option<i64>> = rows.iter().map(|(_, id)| *id).collect();
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(Int64Array::from(ids)),
        ],
    )?)
}

/// Nulls in the *second* sort column of a *middle* file must prevent the
/// `ProgressiveEvalExec` concatenation.
///
/// The middle file ends with (20, NULL), which sorts after every non-null
/// object_id at t = 20 (nulls last), while the last file begins with
/// (20, 5): statistics min/max exclude nulls, so the middle file's non-null
/// object_id max (4) < the last file's min (5) makes the boundary look
/// ordered even though the concatenation emits (20, NULL) before (20, 5).
/// The merge must be kept for the rows to stream in order.
#[tokio::test]
async fn delta_table_nulls_in_second_sort_column_of_middle_file_keep_merge() -> TestResult<()> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "t".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "object_id".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                true,
            ),
        ])
        .await?;

    let files: Vec<Vec<(i64, Option<i64>)>> = vec![
        // Strictly before the middle file on t, so the middle file's second
        // sort column is never inspected.
        (0..10).map(|t| (t, Some(t))).collect(),
        vec![
            (10, Some(0)),
            (12, Some(1)),
            (14, Some(2)),
            (16, Some(3)),
            (20, Some(4)),
            (20, None),
        ],
        vec![(20, Some(5)), (21, Some(6)), (25, Some(7)), (30, Some(8))],
    ];
    for rows in &files {
        table = table
            .write(vec![t_id_batch(rows)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 3);

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("t"), FileSortColumn::asc("object_id")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT t, object_id FROM test_table ORDER BY t, object_id")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    // Sort key mirroring ORDER BY t, object_id (ASC NULLS LAST).
    let mut keys: Vec<(i64, bool, i64)> = Vec::new();
    for batch in &batches {
        let ts = batch.column(0).as_primitive::<Int64Type>().values();
        let ids = batch.column(1).as_primitive::<Int64Type>();
        for (row, t) in ts.iter().enumerate() {
            let id = ids.is_valid(row).then(|| ids.value(row));
            keys.push((*t, id.is_none(), id.unwrap_or_default()));
        }
    }
    assert_eq!(keys.len(), 20);
    assert!(
        keys.windows(2).all(|pair| pair[0] <= pair[1]),
        "results are not sorted by (t, object_id nulls last): {keys:?}"
    );

    assert!(
        !rendered.contains("ProgressiveEvalExec"),
        "expected no ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    Ok(())
}

// --- Column-mapped table ---

/// Physical parquet column names for the hand-written column-mapped table.
const CM_TS_PHYSICAL: &str = "col-4b74c04d-ts";
const CM_VALUE_PHYSICAL: &str = "col-8aa03c9e-value";

/// Write one data file of the column-mapped table, covering timestamps
/// `[start, start + len)`, sorted ascending. Returns the file size in bytes.
fn write_column_mapped_file(path: &std::path::Path, start: i64, len: i64) -> TestResult<u64> {
    use deltalake_core::parquet::arrow::ArrowWriter;

    let schema = Arc::new(Schema::new(vec![
        Field::new(CM_TS_PHYSICAL, DataType::Int64, true),
        Field::new(CM_VALUE_PHYSICAL, DataType::Int64, true),
    ]));
    let timestamps: Vec<i64> = (start..start + len).collect();
    let values: Vec<i64> = timestamps.iter().map(|ts| ts * 10).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(timestamps)),
            Arc::new(Int64Array::from(values)),
        ],
    )?;
    let mut writer = ArrowWriter::try_new(std::fs::File::create(path)?, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(std::fs::metadata(path)?.len())
}

/// Build a Delta table with `delta.columnMapping.mode = name` whose files are
/// sorted by the logical `ts` column with non-overlapping ranges.
///
/// delta-rs does not support writing to column-mapped tables, so the parquet
/// files (using physical column names) and the delta log are written by hand,
/// mirroring the layout of the `table_with_column_mapping` fixture. File
/// statistics are keyed by physical column names, as Delta requires.
fn create_column_mapped_table(root: &std::path::Path) -> TestResult<()> {
    let schema_string = serde_json::json!({
        "type": "struct",
        "fields": [
            {
                "name": "ts",
                "type": "long",
                "nullable": true,
                "metadata": {
                    "delta.columnMapping.id": 1,
                    "delta.columnMapping.physicalName": CM_TS_PHYSICAL,
                },
            },
            {
                "name": "value",
                "type": "long",
                "nullable": true,
                "metadata": {
                    "delta.columnMapping.id": 2,
                    "delta.columnMapping.physicalName": CM_VALUE_PHYSICAL,
                },
            },
        ],
    })
    .to_string();

    let mut actions = vec![
        serde_json::json!({"protocol": {"minReaderVersion": 2, "minWriterVersion": 5}}),
        serde_json::json!({"metaData": {
            "id": "11111111-2222-3333-4444-555555555555",
            "format": {"provider": "parquet", "options": {}},
            "schemaString": schema_string,
            "partitionColumns": [],
            "configuration": {
                "delta.columnMapping.mode": "name",
                "delta.columnMapping.maxColumnId": "2",
            },
            "createdTime": 1700000000000i64,
        }}),
    ];

    for (index, start) in [0i64, 100, 200].into_iter().enumerate() {
        let len = 100i64;
        let name = format!("part-{index:05}.parquet");
        let size = write_column_mapped_file(&root.join(&name), start, len)?;
        let stats = format!(
            r#"{{"numRecords":{len},"minValues":{{"{CM_TS_PHYSICAL}":{min}}},"maxValues":{{"{CM_TS_PHYSICAL}":{max}}},"nullCount":{{"{CM_TS_PHYSICAL}":0}}}}"#,
            min = start,
            max = start + len - 1,
        );
        actions.push(serde_json::json!({"add": {
            "path": name,
            "partitionValues": {},
            "size": size,
            "modificationTime": 1700000000000i64,
            "dataChange": true,
            "stats": stats,
        }}));
    }

    let log_dir = root.join("_delta_log");
    std::fs::create_dir_all(&log_dir)?;
    let commit: String = actions.iter().map(|action| format!("{action}\n")).collect();
    std::fs::write(log_dir.join("00000000000000000000.json"), commit)?;
    Ok(())
}

/// A sort order declared with logical column names works on a column-mapped
/// table: the ordering is translated to physical parquet column names for the
/// scan, and back to logical names on the scan output. The files are
/// non-overlapping, so the merge is replaced by a `ProgressiveEvalExec`
/// concatenation.
#[tokio::test]
async fn delta_table_column_mapped_sort_order_avoids_sort() -> TestResult<()> {
    let temp_dir = tempfile::tempdir()?;
    create_column_mapped_table(temp_dir.path())?;
    let table_url = url::Url::from_directory_path(temp_dir.path().canonicalize()?).unwrap();
    let table = deltalake_core::open_table(table_url).await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("ts")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT ts, value FROM test_table ORDER BY ts")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );

    let mut rows: Vec<(i64, i64)> = Vec::new();
    for batch in &batches {
        let timestamps = batch.column(0).as_primitive::<Int64Type>().values();
        let values = batch.column(1).as_primitive::<Int64Type>().values();
        rows.extend(timestamps.iter().copied().zip(values.iter().copied()));
    }
    assert_eq!(rows.len(), 300);
    assert!(
        rows.windows(2).all(|pair| pair[0].0 <= pair[1].0),
        "results are not sorted by ts"
    );
    // Both columns must have been mapped correctly from physical names.
    assert!(rows.iter().all(|(ts, value)| *value == ts * 10));
    Ok(())
}

/// Scans of tables with deletion vectors must read through a single stream,
/// so the scan partitions are coalesced and the declared ordering is not
/// exposed. Ordered queries still return correctly sorted results, using a
/// full sort.
#[tokio::test]
async fn delta_table_sort_order_with_deletion_vectors_falls_back_to_sort() -> TestResult<()> {
    // Files that do not overlap the original file (live values 1..=8 after
    // the deletion vector) or each other.
    sort_order_with_deletion_vectors_falls_back_to_sort(false, [10, 20]).await
}

/// Asserting that files never overlap is ignored for a scan with deletion
/// vectors: its partitions are coalesced, which interleaves them, so no
/// arrangement of the files can be declared. The files here do overlap, so
/// the statistics cannot prove an order and only the assertion could have
/// produced one; were it applied, the sort would be dropped over an
/// interleaved stream.
///
/// Only some of these files carry a deletion vector, which already splits
/// the scan by store and keeps it to proven orders; the guard for scans
/// where every file carries one is not reachable from this fixture.
#[tokio::test]
async fn delta_table_no_overlap_assertion_with_deletion_vectors_falls_back_to_sort()
-> TestResult<()> {
    sort_order_with_deletion_vectors_falls_back_to_sort(true, [5, 12]).await
}

async fn sort_order_with_deletion_vectors_falls_back_to_sort(
    assume_no_overlap: bool,
    starts: [i32; 2],
) -> TestResult<()> {
    use arrow_array::Int32Array;
    use arrow_array::types::Int32Type;
    use deltalake_core::test_utils::TestTables;

    let tmp_dir = tempfile::tempdir()?;
    fs_extra::dir::copy(
        TestTables::WithDvSmall.as_path(),
        tmp_dir.path(),
        &Default::default(),
    )?;
    let table_dir = tmp_dir.path().join("table-with-dv-small");
    let table_url = url::Url::from_directory_path(table_dir.canonicalize()?).unwrap();
    let mut table = deltalake_core::open_table(table_url).await?;

    // Append files of ten values from each start, each sorted by value.
    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        DataType::Int32,
        true,
    )]));
    for start in starts {
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(start..start + 10))],
        )?;
        table = table
            .write(vec![batch])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 3);

    let ctx = create_session().into_inner();
    ctx.sql("SET datafusion.execution.target_partitions = 4")
        .await?;
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("value")])
        .with_assume_no_overlap_on_sort(assume_no_overlap)
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT value FROM test_table ORDER BY value")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    let values: Vec<i32> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    let mut expected: Vec<i32> = (1..=8)
        .chain(starts.into_iter().flat_map(|start| start..start + 10))
        .collect();
    expected.sort_unstable();
    assert_eq!(values, expected);
    assert!(
        rendered.contains("SortExec"),
        "expected a SortExec for a deletion vector scan:\n{rendered}"
    );
    Ok(())
}

// --- ProgressiveEval concatenation of non-overlapping partitions ---

/// Sum a named metric across a named node type in an executed plan tree.
fn sum_metric(
    plan: &dyn datafusion::physical_plan::ExecutionPlan,
    node: &str,
    metric: &str,
) -> Option<usize> {
    if plan.name() == node {
        return plan
            .metrics()?
            .sum_by_name(metric)
            .map(|value| value.as_usize());
    }
    plan.children()
        .into_iter()
        .find_map(|child| sum_metric(child.as_ref(), node, metric))
}

/// Four mutually non-overlapping files: [0, 100), [100, 200), [200, 300),
/// [300, 400).
fn disjoint_files() -> Vec<Vec<i64>> {
    [0i64, 100, 200, 300]
        .into_iter()
        .map(|start| (start..start + 100).collect())
        .collect()
}

/// With mutually non-overlapping files, the scan partitions are contiguous
/// range-ordered chunks of the ordered file list and the merge is replaced by
/// a `ProgressiveEvalExec` that concatenates them, reporting the partition
/// ranges in the plan.
#[tokio::test]
async fn delta_table_non_overlapping_files_use_progressive_eval() -> TestResult<()> {
    let table = overlapping_delta_table(disjoint_files()).await?;
    let (rendered, timestamps) = query_sorted_with_target_partitions(&table, 2).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec: input_ranges="),
        "expected ProgressiveEvalExec with input ranges in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("2 groups"),
        "expected two contiguous file groups:\n{rendered}"
    );
    assert_eq!(timestamps.len(), 400);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

/// The contiguous chunking must produce exactly the target partition count
/// even when the file count does not divide evenly (here 6 files into 4
/// groups): a shortfall makes DataFusion repartition the scan for
/// parallelism, splitting files across partitions and losing both the
/// declared ordering (full-sort fallback) and the concatenation.
#[tokio::test]
async fn delta_table_progressive_eval_with_uneven_file_count() -> TestResult<()> {
    let files: Vec<Vec<i64>> = (0i64..6)
        .map(|file| (file * 100..file * 100 + 100).collect())
        .collect();
    let table = overlapping_delta_table(files).await?;
    let (rendered, timestamps) = query_sorted_with_target_partitions(&table, 4).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("4 groups"),
        "expected exactly the target partition count of file groups:\n{rendered}"
    );
    assert_eq!(timestamps.len(), 600);
    assert!(timestamps.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

/// Files whose ranges share a boundary value are still ordered: every row of
/// the earlier file is at or below the shared value and every row of the
/// later one at or above it. They form one ordered chain, so the sort is
/// avoided, and the concatenation applies whether the shared value falls
/// inside a group (two files per group) or on a group boundary (one file per
/// group). The order is on the integer column: the writer rounds a
/// timestamp's maximum statistic up to the next millisecond, so timestamp
/// files that touch in the data overlap by their statistics.
#[tokio::test]
async fn delta_table_touching_files_avoid_sort() -> TestResult<()> {
    // File boundaries share the values 99, 199 and 299.
    let files: Vec<Vec<i64>> = [0i64, 99, 199, 299]
        .into_iter()
        .map(|start| (start..start + 100).collect())
        .collect();
    let table = overlapping_delta_table(files).await?;

    for target_partitions in ["2", "4"] {
        let (rendered, batches) = run_query(
            &table,
            &[FileSortColumn::asc("value")],
            &[("datafusion.execution.target_partitions", target_partitions)],
            "SELECT value FROM test_table ORDER BY value",
        )
        .await?;

        assert!(
            !rendered.contains("SortExec"),
            "expected no SortExec in plan with {target_partitions} target partitions:\n{rendered}"
        );
        assert!(
            rendered.contains("ProgressiveEvalExec"),
            "expected ProgressiveEvalExec in plan with {target_partitions} target partitions:\n{rendered}"
        );
        let values: Vec<i64> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(values.len(), 400);
        assert_sorted(&values, "value");
    }
    Ok(())
}

/// A LIMIT over the concatenated partitions is pushed into
/// `ProgressiveEvalExec` as a fetch and terminates the query after the first
/// partition: the later partitions' files are never read.
#[tokio::test]
async fn delta_table_progressive_eval_limit_reads_only_needed_partitions() -> TestResult<()> {
    let table = overlapping_delta_table(disjoint_files()).await?;

    let ctx = create_session().into_inner();
    ctx.sql("SET datafusion.execution.target_partitions = 4")
        .await?;
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\" LIMIT 10")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        rendered.contains("ProgressiveEvalExec: fetch=10"),
        "expected ProgressiveEvalExec with fetch=10 in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );

    let batches = datafusion::physical_plan::collect(plan.clone(), ctx.task_ctx()).await?;
    let timestamps = collect_timestamps(&batches);
    let expected: Vec<i64> = (0..10).map(|s| s * 1_000_000).collect();
    assert_eq!(timestamps, expected);

    // Ten rows fit in the first of the four partitions; only it and the
    // prefetched next partition may have been executed.
    let num_read = sum_metric(plan.as_ref(), "ProgressiveEvalExec", "num_read_inputs")
        .expect("expected num_read_inputs metric on ProgressiveEvalExec");
    assert!(
        num_read <= 2,
        "expected at most 2 of 4 partitions to be executed, got {num_read}"
    );
    Ok(())
}

/// A filtered ordered query still uses the concatenation, and the filter is
/// applied within it.
///
/// The target partition count is kept at the file-group count: with a
/// pushed-down filter and spare target partitions, DataFusion otherwise
/// splits or round-robins the scan input for parallelism, which invalidates
/// the non-overlapping-partitions claim and (correctly) keeps a merge or sort
/// instead.
#[tokio::test]
async fn delta_table_progressive_eval_with_filter() -> TestResult<()> {
    let table = overlapping_delta_table(disjoint_files()).await?;

    let ctx = create_session().into_inner();
    // The predicate prunes one of the four files at planning time.
    ctx.sql("SET datafusion.execution.target_partitions = 3")
        .await?;
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql(
            "SELECT \"timestamp\", value FROM test_table \
             WHERE value >= 150 ORDER BY \"timestamp\"",
        )
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    let timestamps = collect_timestamps(&batches);
    let expected: Vec<i64> = (150..400).map(|s| s * 1_000_000).collect();
    assert_eq!(timestamps, expected);
    Ok(())
}

/// The concatenated results match the plain full-sort baseline (provider
/// without a declared sort order) exactly.
#[tokio::test]
async fn delta_table_progressive_eval_matches_sort_baseline() -> TestResult<()> {
    let table = overlapping_delta_table(disjoint_files()).await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("optimized", provider)?;
    let baseline_provider = table.table_provider().await?;
    ctx.register_table("baseline", baseline_provider)?;

    let query =
        |name: &str| format!("SELECT \"timestamp\", value FROM {name} ORDER BY \"timestamp\"");
    let optimized = ctx.sql(&query("optimized")).await?;
    let optimized_plan = optimized.create_physical_plan().await?;
    let rendered = displayable(optimized_plan.as_ref())
        .indent(true)
        .to_string();
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in optimized plan:\n{rendered}"
    );
    let optimized_batches =
        datafusion::physical_plan::collect(optimized_plan, ctx.task_ctx()).await?;

    let baseline_batches = ctx.sql(&query("baseline")).await?.collect().await?;

    let optimized_rows = collect_timestamps(&optimized_batches);
    let baseline_rows = collect_timestamps(&baseline_batches);
    assert_eq!(optimized_rows, baseline_rows);
    Ok(())
}

/// A join's dynamic filter is pushed into the parquet source by
/// `FilterPushdown::new_post_optimization`, which runs *after* `PushdownSort`
/// has already deleted the `SortExec`. That rebuilds the scan's child around
/// the very file groups the pushdown formed, so the `[part, timestamp]`
/// ordering still holds; dropping it there would leave the
/// `SortPreservingMergeExec` above with an unsatisfied requirement and
/// `SanityCheckPlan` would fail the query outright.
///
/// The shape matters: a small build side keeps the join in `CollectLeft` mode,
/// whose right input order is maintained, and a semi join emits only probe-side
/// columns - with no `ProjectionExec` in between, DataFusion pushes the
/// ordering requirement through the join and down onto the scan.
///
/// The merge above the join must stay a `SortPreservingMergeExec`. A
/// `ProgressiveEvalExec` reads its input one partition at a time, while a
/// `CollectLeft` hash join's dynamic filter parks every probe partition until
/// all of them have reported, so the two deadlock; `ProgressiveEvalRule` keeps
/// the merge for any hash join. The query is executed under a timeout so a
/// regression fails instead of hanging.
#[tokio::test]
async fn delta_table_sort_pushdown_survives_dynamic_filter_rebuild() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let wanted = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )])),
        vec![Arc::new(Int64Array::from(vec![1i64, 2, 3, 150, 250]))],
    )?;
    ctx.register_batch("wanted", wanted)?;

    let df = ctx
        .sql(
            "SELECT \"timestamp\", value, part FROM test_table \
             WHERE value IN (SELECT value FROM wanted) ORDER BY part, \"timestamp\"",
        )
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();

    assert!(
        rendered.contains("DynamicFilter"),
        "expected the join's dynamic filter on the parquet source:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("ProgressiveEvalExec"),
        "expected no ProgressiveEvalExec above a hash join:\n{rendered}"
    );

    // Before the `with_new_input` fix `create_physical_plan` itself failed
    // here, because `SanityCheckPlan` runs after the filter pushdown and saw a
    // scan that had stopped advertising the ordering.
    let batches = tokio::time::timeout(
        std::time::Duration::from_secs(60),
        datafusion::physical_plan::collect(plan, ctx.task_ctx()),
    )
    .await
    .expect("query hung: the merge started only some of the join's partitions")?;

    // Every wanted value is in partition A (B holds 50..150), in timestamp order.
    let keys = collect_string_i64_keys(&batches, 2, 1)?;
    assert_eq!(
        keys,
        [1, 2, 3, 150, 250].map(|value| ("A".to_string(), value))
    );
    Ok(())
}

/// By the time `PushdownSort` offers a sort, DataFusion has already inserted a
/// round-robin `RepartitionExec` beneath `DeltaScanExec` for parallelism on an
/// unordered scan. The pushdown looks through it - the regrouping supplies
/// parallelism that carries an order instead.
#[tokio::test]
async fn delta_table_partition_prefix_pushes_through_round_robin_repartition() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    // No declared file sort order: an ordered scan is left unpartitioned, so
    // this path is reachable only without one.
    let (rendered, batches) = run_query(
        &table,
        &[],
        &[
            ("datafusion.execution.target_partitions", "4"),
            // Round-robin is only judged beneficial for a scan with more rows
            // than one batch; this keeps the fixture small instead.
            ("datafusion.execution.batch_size", "10"),
        ],
        "SELECT \"timestamp\", value, part FROM test_table ORDER BY part",
    )
    .await?;

    assert!(
        !rendered.contains("RepartitionExec"),
        "expected the round-robin repartition to be replaced:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );

    let parts: Vec<String> = collect_string_i64_keys(&batches, 2, 0)?
        .into_iter()
        .map(|(part, _)| part)
        .collect();
    assert_eq!(parts.len(), 400);
    assert_sorted(&parts, "part");
    Ok(())
}

/// With fewer files than target partitions the order-preserving file
/// partitioner splits each file into byte ranges before `PushdownSort` runs.
/// Every piece carries a clone of the whole file's statistics, which used to
/// read as an overlap between two pieces of one file - refusing the pushdown -
/// and to count that file's rows once per piece. The pushdown puts the pieces
/// back together first.
#[tokio::test]
async fn delta_table_partition_prefix_pushes_down_over_split_files() -> TestResult<()> {
    let table = sorted_delta_table().await?;

    let ctx = create_session().into_inner();
    for (key, value) in MANY_CORE_OPTIONS {
        ctx.sql(&format!("SET {key} = {value}"))
            .await?
            .collect()
            .await?;
    }
    let provider = table
        .table_provider()
        .with_file_sort_order([FileSortColumn::asc("timestamp")])
        .await?;
    ctx.register_table("test_table", provider)?;

    let df = ctx
        .sql("SELECT \"timestamp\", value, part FROM test_table ORDER BY part, \"timestamp\"")
        .await?;
    let plan = df.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref())
        .set_show_statistics(true)
        .indent(true)
        .to_string();
    let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains(".parquet:"),
        "expected the byte-range pieces to be reassembled:\n{rendered}"
    );
    // The table holds 400 rows; a file counted once per piece reported 800.
    assert!(
        rendered.contains("Rows=Exact(400)") && !rendered.contains("Rows=Exact(800)"),
        "regrouped statistics should count each file once:\n{rendered}"
    );

    let keys = collect_string_i64_keys(&batches, 2, 0)?;
    assert_eq!(keys.len(), 400);
    assert_sorted(&keys, "(part, timestamp)");
    Ok(())
}

// --- Deletion vectors ---

/// A limit handed to the parquet scan counts raw rows, but deletion vectors
/// are applied above the scan, so a file with deleted rows would come up
/// short. The fixture holds ten rows with two deleted; `LIMIT 8` must return
/// all eight live rows whether the limit arrives through the provider (a
/// plain `LIMIT`) or through a fetch pushed into the exec (`ORDER BY` on the
/// declared order, whose sort is removed before `LimitPushdown` runs).
#[tokio::test]
async fn delta_table_with_deletion_vectors_keeps_limit_above_scan() -> TestResult<()> {
    let table_url =
        url::Url::from_directory_path(deltalake_test::utils::TestTables::WithDvSmall.as_path())
            .unwrap();
    let table = deltalake_core::open_table(table_url).await?;

    for sql in [
        "SELECT value FROM test_table LIMIT 8",
        "SELECT value FROM test_table ORDER BY value LIMIT 8",
    ] {
        let (rendered, batches) = run_query(
            &table,
            &[FileSortColumn::asc("value")],
            &[("datafusion.execution.target_partitions", "1")],
            sql,
        )
        .await?;

        assert!(
            !rendered.contains("limit=8"),
            "expected no limit on the parquet scan for `{sql}`:\n{rendered}"
        );
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(
            rows, 8,
            "`{sql}` lost rows to the deletion vector:\n{rendered}"
        );
    }
    Ok(())
}

// --- Files disjoint on the sort order, but not provably so from statistics ---

const HOURS_PER_DAY: i64 = 24;

fn date_time_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("date", DataType::Int64, false),
        Field::new("time", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ]))
}

/// One row per hour over the half-open `(date, time)` range `start..end`,
/// in (date, time) order.
fn date_time_rows(start: (i64, i64), end: (i64, i64)) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let mut dates = Vec::new();
    let mut times = Vec::new();
    let mut values = Vec::new();
    let (mut date, mut time) = start;
    while (date, time) < end {
        dates.push(date);
        times.push(time);
        values.push(date * HOURS_PER_DAY + time);
        time += 1;
        if time == HOURS_PER_DAY {
            date += 1;
            time = 0;
        }
    }
    (dates, times, values)
}

fn date_time_batch(start: (i64, i64), end: (i64, i64)) -> TestResult<RecordBatch> {
    let (dates, times, values) = date_time_rows(start, end);
    Ok(RecordBatch::try_new(
        date_time_schema(),
        vec![
            Arc::new(Int64Array::from(dates)),
            Arc::new(Int64Array::from(times)),
            Arc::new(Int64Array::from(values)),
        ],
    )?)
}

/// [`date_time_batch`] with a constant "part" partition column appended.
fn partitioned_date_time_batch(
    part: &str,
    start: (i64, i64),
    end: (i64, i64),
) -> TestResult<RecordBatch> {
    let (dates, times, values) = date_time_rows(start, end);
    let parts: Vec<&str> = vec![part; dates.len()];
    let mut fields = date_time_schema().fields().to_vec();
    fields.push(Arc::new(Field::new("part", DataType::Utf8, false)));
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        vec![
            Arc::new(Int64Array::from(dates)),
            Arc::new(Int64Array::from(times)),
            Arc::new(Int64Array::from(values)),
            Arc::new(StringArray::from(parts)),
        ],
    )?)
}

/// Create an unpartitioned table of two files sorted by (date, time), each
/// spanning a day boundary: file a covers (0, 17)..=(1, 9) and file b covers
/// (1, 17)..=(2, 9).
///
/// The files do not overlap on (date, time), but that cannot be proven from
/// per-column min/max statistics: both files report `time` in [0, 23], so the
/// tie on `date` at the boundary (max(a.date) = min(b.date) = 1) falls
/// through to a `time` comparison of min(b.time) = 0 against
/// max(a.time) = 23, which reads as an overlap.
async fn day_boundary_delta_table() -> TestResult<DeltaTable> {
    day_boundary_delta_table_with_files(2).await
}

/// [`day_boundary_delta_table`] widened to `files` files: file *k* covers
/// `(k, 17)..=(k + 1, 9)`, so every adjacent pair shares a date and needs the
/// same unprovable non-overlap.
async fn day_boundary_delta_table_with_files(files: i64) -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "date".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "time".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    for file in 0..files {
        table = table
            .write(vec![date_time_batch((file, 17), (file + 1, 10))?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(
        table.snapshot()?.log_data().num_files(),
        usize::try_from(files)?
    );
    Ok(table)
}

/// Run `ORDER BY date, time` against the day-boundary table with the given
/// session options applied, returning the rendered plan and the (date, time)
/// keys of every result row.
async fn query_day_boundary_sorted(
    table: &DeltaTable,
    options: &[(&str, &str)],
    assume_no_overlap: bool,
) -> TestResult<(String, Vec<(i64, i64)>)> {
    let (rendered, batches) = run_query_assuming(
        table,
        &[FileSortColumn::asc("date"), FileSortColumn::asc("time")],
        options,
        "SELECT date, time, value FROM test_table ORDER BY date, time",
        assume_no_overlap,
    )
    .await?;

    let mut keys = Vec::new();
    for batch in &batches {
        let dates = batch.column(0).as_primitive::<Int64Type>().values();
        let times = batch.column(1).as_primitive::<Int64Type>().values();
        keys.extend(dates.iter().copied().zip(times.iter().copied()));
    }
    Ok((rendered, keys))
}

/// Each file is internally sorted by (date, time) and the two files are
/// disjoint on that ordering, but the per-column statistics cannot show it:
/// the scan keeps the files in separate groups and the query needs a
/// `SortPreservingMergeExec` to interleave them.
#[tokio::test]
async fn delta_table_day_boundary_files_keep_merge() -> TestResult<()> {
    let table = day_boundary_delta_table().await?;
    let (rendered, keys) = query_day_boundary_sorted(
        &table,
        &[("datafusion.execution.target_partitions", "2")],
        false,
    )
    .await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected SortPreservingMergeExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("ProgressiveEvalExec"),
        "expected no ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("2 groups"),
        "expected the two files in separate groups:\n{rendered}"
    );

    // Two files x (7 hours on the first date + 10 on the second).
    assert_eq!(keys.len(), 2 * 17);
    assert_sorted(&keys, "(date, time)");
    Ok(())
}

/// The same files with the no-overlap assertion declared: the scan orders them
/// on their statistics alone and the merge gives way to the `ProgressiveEvalExec`
/// concatenation.
#[tokio::test]
async fn delta_table_day_boundary_files_assumed_disjoint_use_progressive_eval() -> TestResult<()> {
    let table = day_boundary_delta_table().await?;
    let (rendered, keys) = query_day_boundary_sorted(
        &table,
        &[("datafusion.execution.target_partitions", "2")],
        true,
    )
    .await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );

    assert_eq!(keys.len(), 2 * 17);
    assert_sorted(&keys, "(date, time)");
    Ok(())
}

/// Four day-boundary files into two scan partitions, so each group holds two
/// files that DataFusion's statistics-based validation of scan orderings
/// rejects. The declared ordering is dropped from the file scan and
/// re-declared by `DeltaScanExec`, so the query still avoids a sort and the
/// groups still concatenate.
#[tokio::test]
async fn delta_table_day_boundary_assumed_disjoint_multi_file_groups() -> TestResult<()> {
    let table = day_boundary_delta_table_with_files(4).await?;
    let (rendered, keys) = query_day_boundary_sorted(
        &table,
        &[("datafusion.execution.target_partitions", "2")],
        true,
    )
    .await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("2 groups"),
        "expected two multi-file groups:\n{rendered}"
    );
    // The file scan cannot prove its own groups sorted, so only the re-declared
    // ordering above it can be keeping the sort away.
    assert!(
        !rendered.contains("output_ordering="),
        "expected the file scan's declared ordering to be dropped:\n{rendered}"
    );

    assert_eq!(keys.len(), 4 * 17);
    assert_sorted(&keys, "(date, time)");
    Ok(())
}

/// With more target partitions than files but a scan too small for DataFusion
/// to judge the extra partitions worth having, the files stay whole and the
/// concatenation holds. See
/// [`delta_table_assumed_disjoint_interleaved_split_keeps_merge`] for what
/// happens once they are worth splitting.
#[tokio::test]
async fn delta_table_assumed_disjoint_unsplit_files_concatenate() -> TestResult<()> {
    let table = day_boundary_delta_table().await?;
    let (rendered, keys) = query_day_boundary_sorted(
        &table,
        &[("datafusion.execution.target_partitions", "4")],
        true,
    )
    .await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("2 groups"),
        "expected the two files left unsplit:\n{rendered}"
    );

    assert_eq!(keys.len(), 2 * 17);
    assert_sorted(&keys, "(date, time)");
    Ok(())
}

/// The assertion is about overlap *between* files, so it does not license
/// concatenating files whose sort column may contain nulls: each file's nulls
/// sort to its own end and would surface mid-stream. The full sort stays.
#[tokio::test]
async fn delta_table_assumed_disjoint_with_nulls_still_degrades() -> TestResult<()> {
    let table = nullable_sorted_delta_table().await?;
    // A single target partition forces both files into one group.
    let (rendered, timestamps) = query_nullable_sorted_assuming(&table, 1, true).await?;

    assert!(
        rendered.contains("SortExec"),
        "expected SortExec in plan:\n{rendered}"
    );
    assert_sorted_nulls_last(&timestamps);
    Ok(())
}

/// Declaring the assertion on files that really do overlap produces rows in
/// the wrong order, with no error. This documents the hazard the option warns
/// about rather than endorsing it.
#[tokio::test]
async fn delta_table_assumed_disjoint_on_overlapping_files_misorders_rows() -> TestResult<()> {
    let table = overlapping_delta_table(chain_overlapping_files()).await?;
    let (rendered, timestamps) = query_sorted_assuming(
        &table,
        &[("datafusion.execution.target_partitions", "2")],
        true,
    )
    .await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected the assertion to remove the sort:\n{rendered}"
    );
    // Every row is still returned - only the order is wrong.
    assert_eq!(timestamps.len(), 4 * 110);
    assert!(
        !timestamps.windows(2).all(|pair| pair[0] <= pair[1]),
        "expected the false assertion to misorder rows"
    );
    Ok(())
}

// --- The assertion under a partition-column sort pushdown ---

/// Create a table partitioned by "part" holding the day-boundary files: two of
/// them under `part = "A"`, so ordering within that partition needs the
/// non-overlap that statistics cannot show, plus one under `part = "B"` that
/// carries on past both.
async fn partitioned_day_boundary_delta_table() -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "date".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "time".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "part".to_string(),
                DeltaDataType::Primitive(PrimitiveType::String),
                false,
            ),
        ])
        .with_partition_columns(vec!["part"])
        .await?;

    // The three files tile one (date, time) range without overlapping, so the
    // assertion holds of the table as a whole and not merely within a
    // partition - which is what it claims (see
    // `with_assume_no_overlap_on_sort`).
    for (part, start, end) in [
        ("A", (0i64, 17i64), (1i64, 10i64)),
        ("A", (1, 17), (2, 10)),
        ("B", (2, 17), (3, 10)),
    ] {
        table = table
            .write(vec![partitioned_date_time_batch(part, start, end)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 3);
    Ok(table)
}

/// Run `ORDER BY part, date, time` against the partitioned day-boundary table,
/// returning the rendered plan and the (part, date, time) keys of every row.
async fn query_partitioned_day_boundary_sorted(
    table: &DeltaTable,
    assume_no_overlap: bool,
) -> TestResult<(String, Vec<(String, i64, i64)>)> {
    let (rendered, batches) = run_query_assuming(
        table,
        &[FileSortColumn::asc("date"), FileSortColumn::asc("time")],
        &[],
        "SELECT part, date, time FROM test_table ORDER BY part, date, time",
        assume_no_overlap,
    )
    .await?;

    let mut keys: Vec<(String, i64, i64)> = Vec::new();
    for batch in &batches {
        let parts = arrow_cast::cast(batch.column(0), &DataType::Utf8)?;
        let parts = parts.as_string::<i32>();
        let dates = batch.column(1).as_primitive::<Int64Type>().values();
        let times = batch.column(2).as_primitive::<Int64Type>().values();
        for i in 0..batch.num_rows() {
            keys.push((parts.value(i).to_string(), dates[i], times[i]));
        }
    }
    Ok((rendered, keys))
}

/// The day-boundary files inside one value of a partition column.
/// `DeltaScanExec::try_pushdown_sort` orders each partition bucket on the file
/// sort order suffix, which needs the same unprovable non-overlap - so the
/// pushdown refuses and the `SortExec` stays.
#[tokio::test]
async fn delta_table_partitioned_day_boundary_files_keep_sort() -> TestResult<()> {
    let table = partitioned_day_boundary_delta_table().await?;
    let (rendered, keys) = query_partitioned_day_boundary_sorted(&table, false).await?;

    assert!(
        rendered.contains("SortExec"),
        "expected SortExec in plan:\n{rendered}"
    );

    assert_eq!(keys.len(), 3 * 17);
    assert_sorted(&keys, "(part, date, time)");
    Ok(())
}

/// With the no-overlap assertion declared, the pushdown can order the two
/// files of the `part = "A"` bucket and the `SortExec` goes away.
#[tokio::test]
async fn delta_table_partitioned_day_boundary_files_assumed_disjoint_avoid_sort() -> TestResult<()>
{
    let table = partitioned_day_boundary_delta_table().await?;
    let (rendered, keys) = query_partitioned_day_boundary_sorted(&table, true).await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );

    assert_eq!(keys.len(), 3 * 17);
    assert_sorted(&keys, "(part, date, time)");
    Ok(())
}

// --- Descending sort order under the assertion ---

/// One row per hour over `start..end`, in *descending* (date, time) order.
fn descending_date_time_batch(start: (i64, i64), end: (i64, i64)) -> TestResult<RecordBatch> {
    let (mut dates, mut times, mut values) = date_time_rows(start, end);
    dates.reverse();
    times.reverse();
    values.reverse();
    Ok(RecordBatch::try_new(
        date_time_schema(),
        vec![
            Arc::new(Int64Array::from(dates)),
            Arc::new(Int64Array::from(times)),
            Arc::new(Int64Array::from(values)),
        ],
    )?)
}

/// The day-boundary layout mirrored for a descending `(date, time)` order: the
/// later range is written first, and each file's rows run downwards.
async fn descending_day_boundary_delta_table() -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "date".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "time".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    for start in [1i64, 0] {
        table = table
            .write(vec![descending_date_time_batch(
                (start, 17),
                (start + 1, 10),
            )?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 2);
    Ok(table)
}

/// A descending sort order takes each file's range from its maximum down to
/// its minimum, so the assertion must order the files the other way round.
#[tokio::test]
async fn delta_table_descending_day_boundary_assumed_disjoint_avoids_sort() -> TestResult<()> {
    let table = descending_day_boundary_delta_table().await?;
    let (rendered, batches) = run_query_assuming(
        &table,
        &[FileSortColumn::desc("date"), FileSortColumn::desc("time")],
        &[("datafusion.execution.target_partitions", "2")],
        "SELECT date, time FROM test_table ORDER BY date DESC, time DESC",
        true,
    )
    .await?;

    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );

    let mut keys: Vec<(i64, i64)> = Vec::new();
    for batch in &batches {
        let dates = batch.column(0).as_primitive::<Int64Type>().values();
        let times = batch.column(1).as_primitive::<Int64Type>().values();
        keys.extend(dates.iter().copied().zip(times.iter().copied()));
    }
    assert_eq!(keys.len(), 2 * 17);
    assert!(
        keys.windows(2).all(|pair| pair[0] >= pair[1]),
        "results are not sorted by (date, time) descending"
    );
    Ok(())
}

/// The day-boundary layout with a nullable `time` column, each file carrying a
/// null-timed row at its end. The null-free prefix of the declared order is
/// therefore `date` alone.
async fn nullable_day_boundary_delta_table() -> TestResult<DeltaTable> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("date", DataType::Int64, false),
        Field::new("time", DataType::Int64, true),
        Field::new("value", DataType::Int64, false),
    ]));
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "date".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "time".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                true,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    for file in 0i64..2 {
        let (mut dates, times, mut values) = date_time_rows((file, 17), (file + 1, 10));
        let mut times: Vec<Option<i64>> = times.into_iter().map(Some).collect();
        // One null-timed row on the file's last date, which is where a null
        // sorts under `nulls last`.
        dates.push(file + 1);
        times.push(None);
        values.push(-1);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(dates)),
                Arc::new(Int64Array::from(times)),
                Arc::new(Int64Array::from(values)),
            ],
        )?;
        table = table
            .write(vec![batch])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 2);
    Ok(table)
}

/// One file per scan partition lets the file scan declare the whole order,
/// because a single sorted file upholds it nulls and all. Reading the files
/// back to back does not: each file's nulls sit at its own end and would
/// surface in the middle of the stream. The assertion covers overlap between
/// files, not that, so the claim it licenses stops at the null-free prefix and
/// the merge stays.
#[tokio::test]
async fn delta_table_assumed_disjoint_single_file_groups_with_nulls_keep_merge() -> TestResult<()> {
    let table = nullable_day_boundary_delta_table().await?;
    let (rendered, batches) = run_query_assuming(
        &table,
        &[FileSortColumn::asc("date"), FileSortColumn::asc("time")],
        &[("datafusion.execution.target_partitions", "2")],
        "SELECT date, time FROM test_table ORDER BY date, time",
        true,
    )
    .await?;

    assert!(
        !rendered.contains("ProgressiveEvalExec"),
        "expected no ProgressiveEvalExec in plan:\n{rendered}"
    );

    let mut keys: Vec<(i64, bool, Option<i64>)> = Vec::new();
    for batch in &batches {
        let dates = batch.column(0).as_primitive::<Int64Type>().values();
        let times = batch.column(1).as_primitive::<Int64Type>();
        for row in 0..batch.num_rows() {
            let time = times.is_valid(row).then(|| times.value(row));
            keys.push((dates[row], time.is_none(), time));
        }
    }
    assert_eq!(keys.len(), 2 * 18);
    assert_sorted(&keys, "(date, time) with nulls last");
    Ok(())
}

/// DataFusion splits a scan's files into byte ranges to fill its target
/// partitions once the table is worth the trouble, which for these fixtures
/// means lowering `repartition_file_min_size` to reach the same path a real
/// table reaches on size alone. The split is a contiguous re-cut of the same
/// ordered file list, so the arrangement survives it and the concatenation
/// should too.
#[tokio::test]
async fn delta_table_assumed_disjoint_survives_byte_range_splitting() -> TestResult<()> {
    let table = day_boundary_delta_table_with_files(8).await?;
    let (rendered, keys) = query_day_boundary_sorted(
        &table,
        &[
            ("datafusion.execution.target_partitions", "4"),
            ("datafusion.execution.batch_size", "10"),
            ("datafusion.optimizer.repartition_file_min_size", "1"),
        ],
        true,
    )
    .await?;

    // The files were re-cut mid-file to fill the four partitions, which is
    // what a table large enough to be worth splitting gets on size alone.
    assert!(
        rendered.contains(".parquet:0..") && rendered.contains("4 groups"),
        "expected the files split into four byte-range groups:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );

    assert_eq!(keys.len(), 8 * 17);
    assert_sorted(&keys, "(date, time)");
    Ok(())
}

/// Once DataFusion judges the extra partitions worth having, a scan with one
/// file per group gets its order-preserving repartitioner, which appends the
/// new groups and deals each file's byte ranges across them. That interleaves
/// the files - the first group takes the front of one and the second the front
/// of the next - so reading the partitions in order no longer walks the ordered
/// stream and the arrangement is rightly withdrawn. The merge keeps the rows in
/// order; only the concatenation is lost.
///
/// The scan refusing to repartition itself does not prevent this: DataFusion's
/// optimizer still calls `repartitioned` on the parquet scan directly.
#[tokio::test]
async fn delta_table_assumed_disjoint_interleaved_split_keeps_merge() -> TestResult<()> {
    let table = day_boundary_delta_table().await?;
    let (rendered, keys) = query_day_boundary_sorted(
        &table,
        &[
            ("datafusion.execution.target_partitions", "4"),
            ("datafusion.execution.batch_size", "10"),
        ],
        true,
    )
    .await?;

    assert!(
        rendered.contains(".parquet:0..") && rendered.contains("4 groups"),
        "expected the files dealt across four groups:\n{rendered}"
    );
    assert!(
        !rendered.contains("ProgressiveEvalExec"),
        "expected the interleaving to withdraw the arrangement:\n{rendered}"
    );
    assert!(
        rendered.contains("SortPreservingMergeExec"),
        "expected the merge to keep the rows ordered:\n{rendered}"
    );

    assert_eq!(keys.len(), 2 * 17);
    assert_sorted(&keys, "(date, time)");
    Ok(())
}

/// An operator between the merge and the scan must not cost the concatenation.
/// A computed column in the select list puts a projection there, and the
/// statistics proof already reaches through such nodes because per-partition
/// statistics propagate up them; the assertion reaches through them by walking
/// down to the scan that makes it.
#[tokio::test]
async fn delta_table_assumed_disjoint_reaches_through_a_projection() -> TestResult<()> {
    let table = day_boundary_delta_table().await?;
    let (rendered, batches) = run_query_assuming(
        &table,
        &[FileSortColumn::asc("date"), FileSortColumn::asc("time")],
        &[("datafusion.execution.target_partitions", "2")],
        "SELECT date, time, value + 1 AS v FROM test_table ORDER BY date, time",
        true,
    )
    .await?;

    assert!(
        rendered.contains("ProjectionExec"),
        "expected a projection between the merge and the scan:\n{rendered}"
    );
    assert!(
        rendered.contains("ProgressiveEvalExec"),
        "expected ProgressiveEvalExec in plan:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortPreservingMergeExec"),
        "expected no SortPreservingMergeExec in plan:\n{rendered}"
    );

    let mut keys = Vec::new();
    for batch in &batches {
        let dates = batch.column(0).as_primitive::<Int64Type>().values();
        let times = batch.column(1).as_primitive::<Int64Type>().values();
        keys.extend(dates.iter().copied().zip(times.iter().copied()));
    }
    assert_eq!(keys.len(), 2 * 17);
    assert_sorted(&keys, "(date, time)");
    Ok(())
}

/// Create a table with a non-nullable `Double` column `x`, one file per entry
/// of `files`, each written as given.
async fn float_delta_table(files: Vec<Vec<f64>>) -> TestResult<DeltaTable> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![StructField::new(
            "x".to_string(),
            DeltaDataType::Primitive(PrimitiveType::Double),
            false,
        )])
        .await?;
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, false)]));
    let expected_files = files.len();
    for values in files {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(arrow_array::Float64Array::from(values))],
        )?;
        table = table
            .write(vec![batch])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), expected_files);
    Ok(table)
}

fn collect_floats(batches: &[RecordBatch]) -> Vec<f64> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<arrow_array::types::Float64Type>()
                .values()
                .to_vec()
        })
        .collect()
}

/// Compare float results exactly, NaN included.
fn assert_floats_eq(actual: &[f64], expected: &[f64], rendered: &str) {
    assert!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.total_cmp(b).is_eq()),
        "expected {expected:?}, got {actual:?} from plan:\n{rendered}"
    );
}

/// NaN sorts after every other value but is left out of the min/max
/// statistics, and nothing counts it. Two files sorted on a float column whose
/// statistics look disjoint may therefore not be: the first file's NaN belongs
/// after the second file's values. Neither reading the files back-to-back in
/// one group nor concatenating one group per file is safe.
#[tokio::test]
async fn delta_table_float_sort_order_with_nan_stays_sorted() -> TestResult<()> {
    let table = float_delta_table(vec![vec![1.0, 2.0, f64::NAN], vec![3.0, 4.0, 5.0]]).await?;
    for assume_no_overlap in [false, true] {
        for target_partitions in [1, 2] {
            let (rendered, batches) = run_query_assuming(
                &table,
                &[FileSortColumn::asc("x")],
                &[
                    (
                        "datafusion.execution.target_partitions",
                        &target_partitions.to_string(),
                    ),
                    ("datafusion.optimizer.repartition_file_scans", "false"),
                ],
                "SELECT x FROM test_table ORDER BY x",
                assume_no_overlap,
            )
            .await?;
            assert!(
                !rendered.contains("ProgressiveEvalExec"),
                "float statistics must not prove partitions disjoint:\n{rendered}"
            );
            assert_floats_eq(
                &collect_floats(&batches),
                &[1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN],
                &rendered,
            );
        }
    }
    Ok(())
}

/// The same hazard without any declared sort order: the per-partition sorts
/// of an ordinary `ORDER BY` are not concatenated on the strength of float
/// statistics either.
#[tokio::test]
async fn delta_table_float_order_by_with_nan_without_sort_order_stays_sorted() -> TestResult<()> {
    let table = float_delta_table(vec![vec![1.0, f64::NAN, 2.0], vec![5.0, 3.0, 4.0]]).await?;
    let (rendered, batches) = run_query(
        &table,
        &[],
        &[("datafusion.execution.target_partitions", "2")],
        "SELECT x FROM test_table WHERE x > 0 ORDER BY x DESC",
    )
    .await?;
    assert!(
        !rendered.contains("ProgressiveEvalExec"),
        "float statistics must not prove partitions disjoint:\n{rendered}"
    );
    assert_floats_eq(
        &collect_floats(&batches),
        &[f64::NAN, 5.0, 4.0, 3.0, 2.0, 1.0],
        &rendered,
    );
    Ok(())
}

/// When a per-partition `SortExec` remains under the merge (here because a
/// multi-file group holds a trailing null in the sort column, so the scan
/// declares no ordering even though the partitions have disjoint exact
/// statistics), `ProgressiveEvalRule` keeps `SortPreservingMergeExec` for both
/// unbounded and limited queries so the per-partition sorts run in parallel.
#[tokio::test]
async fn delta_table_sort_exec_keeps_merge() -> TestResult<()> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                true,
            ),
            StructField::new(
                "value".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;
    for (index, start) in [0i64, 50, 100, 150, 200, 250, 300, 350]
        .into_iter()
        .enumerate()
    {
        let nulls = if index == 7 { 2 } else { 0 };
        table = table
            .write(vec![nullable_batch((start..start + 50).collect(), nulls)?])
            .with_save_mode(SaveMode::Append)
            .await?;
    }
    assert_eq!(table.snapshot()?.log_data().num_files(), 8);

    let options = [
        ("datafusion.execution.target_partitions", "4"),
        ("datafusion.optimizer.enable_sort_pushdown", "false"),
        ("datafusion.optimizer.repartition_file_scans", "false"),
    ];

    // Check unbounded, a limit above the per-partition row count (so `SortExec`
    // retains exact per-partition statistics), and a small limit.
    for (sql, expected_len) in [
        (
            "SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\"",
            402usize,
        ),
        (
            "SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\" LIMIT 250",
            250,
        ),
        (
            "SELECT \"timestamp\", value FROM test_table ORDER BY \"timestamp\" LIMIT 10",
            10,
        ),
    ] {
        let (rendered, batches) =
            run_query(&table, &[FileSortColumn::asc("timestamp")], &options, sql).await?;
        assert!(
            rendered.contains("SortExec"),
            "expected per-partition SortExec for `{sql}`:\n{rendered}"
        );
        assert!(
            rendered.contains("SortPreservingMergeExec"),
            "expected SortPreservingMergeExec over SortExec for `{sql}`:\n{rendered}"
        );
        assert!(
            !rendered.contains("ProgressiveEvalExec"),
            "expected no ProgressiveEvalExec over SortExec for `{sql}`:\n{rendered}"
        );
        let timestamps: Vec<Option<i64>> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<TimestampMicrosecondType>()
                    .iter()
            })
            .collect();
        assert_eq!(timestamps.len(), expected_len);
        let keys: Vec<(bool, i64)> = timestamps
            .iter()
            .map(|ts| (ts.is_none(), ts.unwrap_or(0)))
            .collect();
        assert_sorted(&keys, "timestamp with nulls last");
    }
    Ok(())
}

/// Non-Delta tables registered in a `DeltaSessionContext` (such as a Parquet
/// listing table declaring a file sort order over range-ordered files, where no
/// `SortExec` is planned and per-partition statistics are exact and disjoint)
/// are left untouched by `ProgressiveEvalRule`.
#[tokio::test]
async fn non_delta_parquet_table_in_delta_session_keeps_merge() -> TestResult<()> {
    use datafusion::prelude::{ParquetReadOptions, col};
    use deltalake_core::parquet::arrow::ArrowWriter;

    let temp_dir = tempfile::tempdir()?;
    let schema = Arc::new(Schema::new(vec![Field::new("t", DataType::Int64, false)]));
    for (index, start) in [0i64, 100].into_iter().enumerate() {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(start..start + 100))],
        )?;
        let path = temp_dir.path().join(format!("part-{index:05}.parquet"));
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(path)?, Arc::clone(&schema), None)?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let ctx = create_session().into_inner();
    for (key, value) in [
        ("datafusion.execution.target_partitions", "2"),
        ("datafusion.optimizer.repartition_file_scans", "false"),
    ] {
        ctx.sql(&format!("SET {key} = {value}")).await?;
    }
    ctx.register_parquet(
        "pq_table",
        temp_dir.path().to_str().unwrap(),
        ParquetReadOptions::default().file_sort_order(vec![vec![col("t").sort(true, false)]]),
    )
    .await?;

    for (sql, expected) in [
        (
            "SELECT t FROM pq_table ORDER BY t",
            (0..200).collect::<Vec<_>>(),
        ),
        (
            "SELECT t FROM pq_table ORDER BY t LIMIT 10",
            (0..10).collect::<Vec<_>>(),
        ),
    ] {
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let rendered = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            !rendered.contains("SortExec"),
            "expected streaming Parquet scan without SortExec for `{sql}`:\n{rendered}"
        );
        assert!(
            rendered.contains("SortPreservingMergeExec"),
            "expected SortPreservingMergeExec for non-Delta Parquet table `{sql}`:\n{rendered}"
        );
        assert!(
            !rendered.contains("ProgressiveEvalExec"),
            "expected no ProgressiveEvalExec for non-Delta Parquet table `{sql}`:\n{rendered}"
        );

        let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
        let values: Vec<i64> = batches
            .iter()
            .flat_map(|batch| batch.column(0).as_primitive::<Int64Type>().values().iter())
            .copied()
            .collect();
        assert_eq!(values, expected);
    }
    Ok(())
}

/// When a filter pushed into the parquet scan pins the leading declared sort
/// column to a constant value (`day = DATE ...`), DataFusion's
/// `FileScanConfig` records the column as a constant in its equivalence group
/// and strips it from `oeq_class`. `DeltaScanExec` must carry that equivalence
/// information across to its output properties; otherwise, when the file is
/// split across byte ranges, `PushdownSort` delegates to the parquet scan
/// (which returns `Exact`), leaving a `SortPreservingMergeExec` on the full
/// sort order that fails `SanityCheckPlan`.
#[tokio::test]
async fn delta_table_constant_filter_on_leading_sort_column_across_byte_ranges() -> TestResult<()> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "day".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Date),
                false,
            ),
            StructField::new(
                "timestamp".to_string(),
                DeltaDataType::Primitive(PrimitiveType::TimestampNtz),
                false,
            ),
            StructField::new(
                "id".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    let schema = Arc::new(Schema::new(vec![
        Field::new("day", DataType::Date32, false),
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("id", DataType::Int64, false),
    ]));

    // 2026-11-25 is 20782 days since 1970-01-01.
    let target_day: i32 = 20_782;
    let rows_per_day: i64 = 200;
    for day in [target_day, target_day + 1] {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Date32Array::from(vec![day; rows_per_day as usize])),
                Arc::new(TimestampMicrosecondArray::from_iter_values(
                    (0..rows_per_day).map(|i| (i / 2) * 1_000_000),
                )),
                Arc::new(Int64Array::from_iter_values(0..rows_per_day)),
            ],
        )?;
        table = table
            .write(vec![batch])
            .with_save_mode(SaveMode::Append)
            .await?;
    }

    let (rendered, batches) = run_query(
        &table,
        &[
            FileSortColumn::asc("day"),
            FileSortColumn::asc("timestamp"),
            FileSortColumn::asc("id"),
        ],
        &[
            ("datafusion.execution.target_partitions", "4"),
            ("datafusion.optimizer.repartition_file_min_size", "1"),
        ],
        r#"SELECT day, "timestamp", id FROM test_table WHERE day = DATE '2026-11-25' ORDER BY day, "timestamp", id"#,
    )
    .await?;

    assert!(
        rendered.contains(".parquet:0..") && rendered.contains("4 groups"),
        "expected the day's file split into four byte-range groups:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );

    let mut keys = Vec::new();
    for batch in &batches {
        let days = batch.column(0).as_primitive::<Date32Type>().values();
        let timestamps = batch
            .column(1)
            .as_primitive::<TimestampMicrosecondType>()
            .values();
        let ids = batch.column(2).as_primitive::<Int64Type>().values();
        for row in 0..batch.num_rows() {
            assert_eq!(days[row], target_day);
            keys.push((days[row], timestamps[row], ids[row]));
        }
    }
    assert_eq!(keys.len(), rows_per_day as usize);
    assert_sorted(&keys, "(day, timestamp, id)");
    Ok(())
}

/// Companion to [`delta_table_constant_filter_on_leading_sort_column_across_byte_ranges`]:
/// a column-to-column equality filter (`WHERE b = a`) puts `{b, a}` into the
/// parquet scan's equivalence group with `b` as the canonical representative,
/// rewriting its projected `oeq_class` from `[a ASC, c ASC]` to `[b ASC, c ASC]`
/// without adding any constants. `DeltaScanExec` must project the full
/// `EquivalenceProperties` (not just `constants()`), otherwise the same
/// `PushdownSort` → `SanityCheckPlan` mismatch occurs when a file is read as
/// several byte ranges, and projecting away `b` drops the ordering altogether.
#[tokio::test]
async fn delta_table_column_equality_filter_on_leading_sort_column_across_byte_ranges()
-> TestResult<()> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "a".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "b".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
            StructField::new(
                "c".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
        Field::new("c", DataType::Int64, false),
    ]));

    let num_rows: i64 = 200;
    let a_vals: Vec<i64> = (0..num_rows).map(|i| i / 2).collect();
    let b_vals: Vec<i64> = (0..num_rows)
        .map(|i| if i % 2 == 0 { i / 2 } else { i / 2 + 1000 })
        .collect();
    let c_vals: Vec<i64> = (0..num_rows).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(a_vals)),
            Arc::new(Int64Array::from(b_vals)),
            Arc::new(Int64Array::from(c_vals)),
        ],
    )?;
    table = table
        .write(vec![batch])
        .with_save_mode(SaveMode::Append)
        .await?;

    let options = &[
        ("datafusion.execution.target_partitions", "4"),
        ("datafusion.optimizer.repartition_file_min_size", "1"),
    ];
    let sort_order = &[FileSortColumn::asc("a"), FileSortColumn::asc("c")];

    // Both `a` and `b` in the output schema: `input.oeq_class` has `[b ASC, c ASC]`,
    // so dropping `{b, a}` from `eq_group` fails `SanityCheckPlan` on `ORDER BY a, c`.
    let (rendered, batches) = run_query(
        &table,
        sort_order,
        options,
        "SELECT a, b, c FROM test_table WHERE b = a ORDER BY a, c",
    )
    .await?;

    assert!(
        rendered.contains(".parquet:0..") && rendered.contains("4 groups"),
        "expected the file split into four byte-range groups:\n{rendered}"
    );
    assert!(
        !rendered.contains("SortExec"),
        "expected no SortExec in plan:\n{rendered}"
    );

    let mut keys = Vec::new();
    for batch in &batches {
        let a = batch.column(0).as_primitive::<Int64Type>().values();
        let b = batch.column(1).as_primitive::<Int64Type>().values();
        let c = batch.column(2).as_primitive::<Int64Type>().values();
        for row in 0..batch.num_rows() {
            assert_eq!(a[row], b[row]);
            keys.push((a[row], c[row]));
        }
    }
    assert_eq!(keys.len(), (num_rows / 2) as usize);
    assert_sorted(&keys, "(a, c)");

    // `b` only in the filter, not projected in the output schema: projecting the
    // full `EquivalenceProperties` still recovers `[a ASC, c ASC]` through `b = a`.
    let (rendered_proj, batches_proj) = run_query(
        &table,
        sort_order,
        options,
        "SELECT a, c FROM test_table WHERE b = a ORDER BY a, c",
    )
    .await?;

    assert!(
        rendered_proj.contains(".parquet:0..") && rendered_proj.contains("4 groups"),
        "expected the file split into four byte-range groups:\n{rendered_proj}"
    );
    assert!(
        !rendered_proj.contains("SortExec"),
        "expected no SortExec in projected plan:\n{rendered_proj}"
    );

    let mut proj_keys = Vec::new();
    for batch in &batches_proj {
        let a = batch.column(0).as_primitive::<Int64Type>().values();
        let c = batch.column(1).as_primitive::<Int64Type>().values();
        for row in 0..batch.num_rows() {
            proj_keys.push((a[row], c[row]));
        }
    }
    assert_eq!(proj_keys, keys);
    Ok(())
}

/// Regression test for schema-overridden sort columns (`DeltaScanConfig::with_schema`):
/// when the scan overrides a declared sort column's output Arrow type so that it
/// differs from the parquet read schema, `DeltaScanExec` does not carry the input
/// ordering across the type change (which may not even preserve order, e.g.
/// `Int32 -> Utf8`). `delegate_pushdown_sort` must not relay the child's `Exact`
/// when the rebuilt `DeltaScanExec`'s own properties do not satisfy `order`;
/// otherwise `PushdownSort` removes `SortExec` below `SortPreservingMergeExec`
/// and fails `SanityCheckPlan` (or returns misordered rows on a single partition).
#[tokio::test]
async fn delta_table_overridden_sort_column_type_keeps_sort_across_partitions() -> TestResult<()> {
    let mut table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "a".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Integer),
                false,
            ),
            StructField::new(
                "b".to_string(),
                DeltaDataType::Primitive(PrimitiveType::Long),
                false,
            ),
        ])
        .await?;

    let write_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int64, false),
    ]));

    let num_rows: i32 = 200;
    for range in [0..100, 100..num_rows] {
        let batch = RecordBatch::try_new(
            Arc::clone(&write_schema),
            vec![
                Arc::new(Int32Array::from_iter_values(range.clone())),
                Arc::new(Int64Array::from_iter_values(range.map(i64::from))),
            ],
        )?;
        table = table
            .write(vec![batch])
            .with_save_mode(SaveMode::Append)
            .await?;
    }

    // Override `a` from Int32 to Int64 via `with_schema`: `output_schema` and
    // `input.schema()` disagree on `a`'s type, so `DeltaScanExec` does not carry
    // the ordering across. `delegate_pushdown_sort` must downgrade the child's
    // `Exact` so `SortExec` stays instead of failing `SanityCheckPlan`.
    let overridden_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]));
    let config = DeltaScanConfig::default()
        .with_schema(overridden_schema)
        .with_file_sort_order([FileSortColumn::asc("a")]);
    let provider = Arc::new(DeltaScanNext::new(
        table.snapshot()?.snapshot().clone(),
        config,
    )?);

    let expected: Vec<i64> = (0..i64::from(num_rows)).collect();

    for target_partitions in [1, 2] {
        let ctx = create_session().into_inner();
        table.update_datafusion_session(&ctx.state())?;
        ctx.sql(&format!(
            "SET datafusion.execution.target_partitions = {target_partitions}"
        ))
        .await?;
        ctx.register_table("test_table", Arc::clone(&provider) as _)?;

        let plan = ctx
            .sql("SELECT a, b FROM test_table ORDER BY a")
            .await?
            .create_physical_plan()
            .await?;
        let rendered = displayable(plan.as_ref()).indent(true).to_string();
        let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;

        assert!(
            rendered.contains("SortExec"),
            "expected SortExec to remain for target_partitions={target_partitions}:\n{rendered}"
        );

        let mut actual: Vec<i64> = Vec::new();
        for batch in &batches {
            let col = batch.column(0).as_primitive::<Int64Type>().values();
            actual.extend(col.iter().copied());
        }
        assert_eq!(actual, expected);
    }
    Ok(())
}
