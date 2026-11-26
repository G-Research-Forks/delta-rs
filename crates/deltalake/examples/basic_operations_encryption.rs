use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::{fs, vec};

use deltalake::arrow::{
    array::{Int32Array, StringArray, TimestampMicrosecondArray},
    datatypes::{DataType as ArrowDataType, Field, Schema, Schema as ArrowSchema, TimeUnit},
    record_batch::RecordBatch,
};
use deltalake::datafusion::{
    assert_batches_sorted_eq,
    common::test_util::format_batches,
    config::EncryptionFactoryOptions,
    dataframe::DataFrame,
    error::DataFusionError,
    execution::parquet_encryption::EncryptionFactory,
    logical_expr::{col, lit},
    prelude::SessionContext,
};
use deltalake::kernel::{DataType, PrimitiveType, StructField};
use deltalake::operations::collect_sendable_stream;
use deltalake::operations::optimize::OptimizeType;
use deltalake::parquet::encryption::decrypt::FileDecryptionProperties;
use deltalake::parquet::encryption::encrypt::FileEncryptionProperties;
use deltalake::{DeltaTable, DeltaTableBuilder, DeltaTableError, Path};
use tempfile::TempDir;
use url::Url;

type EncryptionFactoryRef = Arc<dyn EncryptionFactory>;

/// Minimal in-memory [`EncryptionFactory`] that generates a unique key per file for demonstration.
#[derive(Debug, Default)]
struct MockKmsClient {
    encryption_keys: Mutex<HashMap<Path, Vec<u8>>>,
    counter: AtomicU64,
}

#[async_trait::async_trait]
impl EncryptionFactory for MockKmsClient {
    async fn get_file_encryption_properties(
        &self,
        _config: &EncryptionFactoryOptions,
        _schema: &Arc<Schema>,
        file_path: &Path,
    ) -> deltalake::datafusion::error::Result<Option<Arc<FileEncryptionProperties>>> {
        let file_idx = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut key = [0u8; 16];
        key[..8].copy_from_slice(&file_idx.to_le_bytes());
        let key = key.to_vec();
        let filename = Path::from(file_path.filename().unwrap_or(file_path.as_ref()));
        self.encryption_keys
            .lock()
            .unwrap()
            .insert(filename, key.clone());
        Ok(Some(FileEncryptionProperties::builder(key).build()?))
    }

    async fn get_file_decryption_properties(
        &self,
        _config: &EncryptionFactoryOptions,
        file_path: &Path,
    ) -> deltalake::datafusion::error::Result<Option<Arc<FileDecryptionProperties>>> {
        let filename = Path::from(file_path.filename().unwrap_or(file_path.as_ref()));
        let key = self
            .encryption_keys
            .lock()
            .unwrap()
            .get(&filename)
            .cloned()
            .ok_or_else(|| {
                DataFusionError::Execution(format!("No encryption key found for file: {file_path}"))
            })?;
        Ok(Some(FileDecryptionProperties::builder(key).build()?))
    }
}

fn get_table_columns() -> Vec<StructField> {
    vec![
        StructField::new(
            String::from("int"),
            DataType::Primitive(PrimitiveType::Integer),
            false,
        ),
        StructField::new(
            String::from("string"),
            DataType::Primitive(PrimitiveType::String),
            true,
        ),
        StructField::new(
            String::from("timestamp"),
            DataType::Primitive(PrimitiveType::TimestampNtz),
            true,
        ),
    ]
}

fn get_table_schema() -> Arc<Schema> {
    Arc::new(ArrowSchema::new(vec![
        Field::new("int", ArrowDataType::Int32, false),
        Field::new("string", ArrowDataType::Utf8, true),
        Field::new(
            "timestamp",
            ArrowDataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
    ]))
}

fn get_table_batches() -> RecordBatch {
    let schema = get_table_schema();

    let int_values = Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    let str_values = StringArray::from(vec!["A", "B", "C", "B", "A", "C", "A", "B", "B", "A", "A"]);
    let ts_values = TimestampMicrosecondArray::from(vec![
        1000000012, 1000000012, 1000000012, 1000000012, 500012305, 500012305, 500012305, 500012305,
        500012305, 500012305, 500012305,
    ]);
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(int_values),
            Arc::new(str_values),
            Arc::new(ts_values),
        ],
    )
    .unwrap()
}

fn table_with_crypto(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<DeltaTable, DeltaTableError> {
    let url = Url::parse(&format!("file://{uri}")).unwrap();
    DeltaTableBuilder::from_url(url)?
        .with_encryption_factory(Arc::clone(encryption_factory))
        .build()
}

async fn create_table(
    uri: &str,
    table_name: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<DeltaTable, DeltaTableError> {
    fs::remove_dir_all(uri)?;
    fs::create_dir(uri)?;
    let table = table_with_crypto(uri, encryption_factory)?;

    let table = table
        .create()
        .with_columns(get_table_columns())
        .with_table_name(table_name)
        .with_comment("A table to show how delta-rs works with Parquet encryption")
        .await?;

    assert_eq!(table.version(), Some(0));

    let batch = get_table_batches();
    let table = table.write(vec![batch.clone()]).await?;
    assert_eq!(table.version(), Some(1));

    // Append records to the table
    let table = table.write(vec![batch]).await?;
    assert_eq!(table.version(), Some(2));

    Ok(table)
}

async fn read_table(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;
    let (_table, stream) = table.scan_table().await?;
    let data: Vec<RecordBatch> = collect_sendable_stream(stream).await?;
    println!("=== Read Table ===");
    println!("{}", format_batches(&data)?);
    Ok(())
}

async fn update_table(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;
    let version = table.version().unwrap();

    let (table, metrics) = table
        .update()
        .with_predicate(col("int").eq(lit(1)))
        .with_update("int", "100")
        .await?;

    assert_eq!(table.version(), Some(version + 1));
    println!("=== Update Table ===");
    println!("{metrics:?}");
    Ok(())
}

async fn delete_from_table(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;
    let version = table.version().unwrap();

    let (table, metrics) = table.delete().with_predicate(col("int").eq(lit(2))).await?;

    assert_eq!(table.version(), Some(version + 1));
    println!("=== Delete From Table ===");
    println!("{metrics:?}");
    Ok(())
}

fn merge_source(schema: Arc<Schema>) -> DataFrame {
    let ctx = SessionContext::new();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30])),
            Arc::new(StringArray::from(vec!["B", "C", "X"])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                1000000012, 1000000012, 1000000012,
            ])),
        ],
    )
    .unwrap();
    ctx.read_batch(batch).unwrap()
}

async fn merge_table(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;

    let source = merge_source(get_table_schema());

    let (table, _metrics) = table
        .merge(source, col("target.int").eq(col("source.int")))
        .with_source_alias("source")
        .with_target_alias("target")
        .when_not_matched_by_source_delete(|delete| delete)?
        .await?;

    let expected = [
        "+-----+--------+----------------------------+",
        "| int | string | timestamp                  |",
        "+-----+--------+----------------------------+",
        "| 10  | A      | 1970-01-01T00:08:20.012305 |",
        "| 10  | A      | 1970-01-01T00:08:20.012305 |",
        "+-----+--------+----------------------------+",
    ];

    let (_table, stream) = table.scan_table().await?;
    let data: Vec<RecordBatch> = collect_sendable_stream(stream).await?;
    assert_batches_sorted_eq!(&expected, &data);
    Ok(())
}

async fn optimize_table_z_order(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;
    let (_table, metrics) = table
        .optimize()
        .with_type(OptimizeType::ZOrder(vec![
            "timestamp".to_string(),
            "int".to_string(),
        ]))
        .await?;
    println!("\nOptimize Z-Order:\n{metrics:?}\n");
    Ok(())
}

async fn optimize_table_compact(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;
    let (_table, metrics) = table.optimize().with_type(OptimizeType::Compact).await?;
    println!("\nOptimize Compact:\n{metrics:?}\n");
    Ok(())
}

async fn round_trip_test(encryption_factory: EncryptionFactoryRef) -> Result<(), DeltaTableError> {
    let temp_dir = TempDir::new()?;
    let uri = temp_dir.path().to_str().unwrap();
    let table_name = "roundtrip";

    create_table(uri, table_name, &encryption_factory).await?;
    optimize_table_z_order(uri, &encryption_factory).await?;
    // Re-create and append to table again so compact has work to do
    create_table(uri, table_name, &encryption_factory).await?;
    optimize_table_compact(uri, &encryption_factory).await?;
    update_table(uri, &encryption_factory).await?;
    delete_from_table(uri, &encryption_factory).await?;
    merge_table(uri, &encryption_factory).await?;
    read_table(uri, &encryption_factory).await?;
    Ok(())
}

#[tokio::main(flavor = "multi_thread", worker_threads = 1)]
async fn main() -> Result<(), DeltaTableError> {
    println!("====================");
    println!("Begin KMS encryption test");
    let encryption_factory: EncryptionFactoryRef = Arc::new(MockKmsClient::default());
    round_trip_test(encryption_factory).await?;
    println!("End KMS encryption test");
    println!("====================");

    Ok(())
}
