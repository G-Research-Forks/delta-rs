#![cfg(feature = "encryption")]

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::{fs, vec};

use arrow::{
    array::{Int32Array, StringArray, TimestampMicrosecondArray},
    datatypes::{DataType as ArrowDataType, Field, Schema, Schema as ArrowSchema, TimeUnit},
    record_batch::RecordBatch,
};
use async_trait::async_trait;
use datafusion::{
    assert_batches_sorted_eq,
    config::EncryptionFactoryOptions,
    dataframe::DataFrame,
    error::DataFusionError,
    execution::parquet_encryption::EncryptionFactory,
    logical_expr::{col, lit},
    prelude::SessionContext,
};
use deltalake_core::datafile::DeltaWriterProperties;
use deltalake_core::delta_datafusion::{DeltaCdfTableProvider, create_session};
use deltalake_core::kernel::transaction::CommitProperties;
use deltalake_core::kernel::{DataType, MetadataValue, PrimitiveType, StructField, TableFeatures};
use deltalake_core::operations::collect_sendable_stream;
use deltalake_core::operations::optimize::{OptimizeType, create_merge_plan};
use deltalake_core::operations::update_table_metadata::TableMetadataUpdate;
use deltalake_core::parquet::encryption::decrypt::FileDecryptionProperties;
use deltalake_core::parquet::encryption::encrypt::FileEncryptionProperties;
use deltalake_core::protocol::SaveMode;
use deltalake_core::table::builder::DeltaTableBuilder;
use deltalake_core::writer::{DeltaWriter, JsonWriter, RecordBatchWriter};
use deltalake_core::{
    BlindDeltaTable, DeltaResult, DeltaTable, DeltaTableError, Path, TableProperty, arrow,
};
use serde_json::json;
use tempfile::TempDir;
use url::Url;

type EncryptionFactoryRef = Arc<dyn EncryptionFactory>;

/// Mock [`EncryptionFactory`] that generates a unique key per file and stores it in memory.
#[derive(Debug, Default)]
struct MockKmsClient {
    encryption_keys: Mutex<HashMap<Path, Vec<u8>>>,
    plaintext_footer: bool,
    column_keys: Vec<String>,
}

impl MockKmsClient {
    fn new() -> Self {
        Self::default()
    }

    fn with_plaintext_footer(mut self, plaintext_footer: bool) -> Self {
        self.plaintext_footer = plaintext_footer;
        self
    }

    fn with_column_keys(mut self, columns: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.column_keys = columns.into_iter().map(Into::into).collect();
        self
    }
}

#[async_trait]
impl EncryptionFactory for MockKmsClient {
    async fn get_file_encryption_properties(
        &self,
        _config: &EncryptionFactoryOptions,
        _schema: &Arc<Schema>,
        file_path: &Path,
    ) -> datafusion::error::Result<Option<Arc<FileEncryptionProperties>>> {
        let key = uuid::Uuid::new_v4().as_bytes().to_vec();
        self.encryption_keys
            .lock()
            .unwrap()
            .insert(file_path.clone(), key.clone());

        let mut builder = FileEncryptionProperties::builder(key.clone())
            .with_plaintext_footer(self.plaintext_footer);
        for column in &self.column_keys {
            builder = builder.with_column_key(column, key.clone());
        }
        Ok(Some(builder.build()?))
    }

    async fn get_file_decryption_properties(
        &self,
        _config: &EncryptionFactoryOptions,
        file_path: &Path,
    ) -> datafusion::error::Result<Option<Arc<FileDecryptionProperties>>> {
        let key = self
            .encryption_keys
            .lock()
            .unwrap()
            .get(file_path)
            .cloned()
            .ok_or_else(|| {
                DataFusionError::Execution(format!("No encryption key found for file: {file_path}"))
            })?;

        let mut builder = FileDecryptionProperties::builder(key.clone());
        for column in &self.column_keys {
            builder = builder.with_column_key(column, key.clone());
        }
        Ok(Some(builder.build()?))
    }
}

fn mock_kms_factory() -> EncryptionFactoryRef {
    Arc::new(MockKmsClient::new())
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

fn table_from_uri(uri: &str) -> Result<DeltaTable, DeltaTableError> {
    let url = Url::parse(&format!("file://{uri}")).unwrap();
    DeltaTableBuilder::from_url(url)?.build()
}

fn table_with_crypto(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<DeltaTable, DeltaTableError> {
    let url = Url::parse(&format!("file://{uri}")).unwrap();
    DeltaTableBuilder::from_url(url)?
        .with_encryption_factory(Arc::clone(encryption_factory), None)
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
        .with_comment("A table to show how delta-rs works")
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
    encryption_factory: Option<&EncryptionFactoryRef>,
) -> Result<Vec<RecordBatch>, DeltaTableError> {
    let mut table = match encryption_factory {
        Some(factory) => table_with_crypto(uri, factory)?,
        None => table_from_uri(uri)?,
    };
    table.load().await?;
    let (_table, stream) = table.scan_table().await?;
    Ok(collect_sendable_stream(stream).await?)
}

async fn update_table(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;
    let version = table.version().unwrap();

    let (table, _metrics) = table
        .update()
        .with_predicate(col("int").eq(lit(1)))
        .with_update("int", "100")
        .await?;

    assert_eq!(table.version(), Some(version + 1));
    Ok(())
}

async fn delete_from_table(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;
    let version = table.version().unwrap();

    let (table, _metrics) = table.delete().with_predicate(col("int").eq(lit(2))).await?;

    assert_eq!(table.version(), Some(version + 1));
    Ok(())
}

fn merge_source() -> DataFrame {
    let ctx = SessionContext::new();
    let schema = get_table_schema();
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

    let source = merge_source();

    let (_table, _metrics) = table
        .merge(source, col("target.int").eq(col("source.int")))
        .with_source_alias("source")
        .with_target_alias("target")
        .when_not_matched_by_source_delete(|delete| delete)?
        .await?;
    Ok(())
}

async fn optimize_table(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
    optimize_type: OptimizeType,
) -> Result<(), DeltaTableError> {
    let mut table = table_with_crypto(uri, encryption_factory)?;
    table.load().await?;
    let (_table, _metrics) = table.optimize().with_type(optimize_type).await?;
    Ok(())
}

async fn optimize_table_z_order(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    optimize_table(
        uri,
        encryption_factory,
        OptimizeType::ZOrder(vec!["timestamp".to_string(), "int".to_string()]),
    )
    .await
}

async fn optimize_table_compact(
    uri: &str,
    encryption_factory: &EncryptionFactoryRef,
) -> Result<(), DeltaTableError> {
    optimize_table(uri, encryption_factory, OptimizeType::Compact).await
}

fn full_table_data() -> Vec<&'static str> {
    vec![
        "+-----+--------+----------------------------+",
        "| int | string | timestamp                  |",
        "+-----+--------+----------------------------+",
        "| 1   | A      | 1970-01-01T00:16:40.000012 |",
        "| 2   | B      | 1970-01-01T00:16:40.000012 |",
        "| 3   | C      | 1970-01-01T00:16:40.000012 |",
        "| 4   | B      | 1970-01-01T00:16:40.000012 |",
        "| 5   | A      | 1970-01-01T00:08:20.012305 |",
        "| 6   | C      | 1970-01-01T00:08:20.012305 |",
        "| 7   | A      | 1970-01-01T00:08:20.012305 |",
        "| 8   | B      | 1970-01-01T00:08:20.012305 |",
        "| 9   | B      | 1970-01-01T00:08:20.012305 |",
        "| 10  | A      | 1970-01-01T00:08:20.012305 |",
        "| 11  | A      | 1970-01-01T00:08:20.012305 |",
        "| 1   | A      | 1970-01-01T00:16:40.000012 |",
        "| 2   | B      | 1970-01-01T00:16:40.000012 |",
        "| 3   | C      | 1970-01-01T00:16:40.000012 |",
        "| 4   | B      | 1970-01-01T00:16:40.000012 |",
        "| 5   | A      | 1970-01-01T00:08:20.012305 |",
        "| 6   | C      | 1970-01-01T00:08:20.012305 |",
        "| 7   | A      | 1970-01-01T00:08:20.012305 |",
        "| 8   | B      | 1970-01-01T00:08:20.012305 |",
        "| 9   | B      | 1970-01-01T00:08:20.012305 |",
        "| 10  | A      | 1970-01-01T00:08:20.012305 |",
        "| 11  | A      | 1970-01-01T00:08:20.012305 |",
        "+-----+--------+----------------------------+",
    ]
}

type ModifyFn =
    for<'a> fn(
        uri: &'a str,
        encryption_factory: &'a EncryptionFactoryRef,
    ) -> Pin<Box<dyn Future<Output = Result<(), DeltaTableError>> + Send + 'a>>;

// Create the table, modify it, and read it back. Verify that the final data is as expected.
async fn run_modify_test(
    write_factory: EncryptionFactoryRef,
    read_factory: Option<&EncryptionFactoryRef>,
    modifier: ModifyFn,
    expected: Vec<String>,
) -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    create_table(uri, "test", &write_factory).await?;
    modifier(uri, &write_factory).await?;
    let data = read_table(uri, read_factory).await?;
    let expected_refs: Vec<&str> = expected.iter().map(AsRef::as_ref).collect();
    assert_batches_sorted_eq!(&expected_refs, &data);
    Ok(())
}

async fn run_create_and_read(
    write_factory: EncryptionFactoryRef,
    read_factory: Option<&EncryptionFactoryRef>,
) -> DeltaResult<()> {
    let expected: Vec<String> = full_table_data().iter().map(|s| s.to_string()).collect();
    run_modify_test(
        write_factory,
        read_factory,
        |_uri, _factory| Box::pin(async { Ok(()) }),
        expected,
    )
    .await
}

async fn run_optimize_compact(
    write_factory: EncryptionFactoryRef,
    read_factory: Option<&EncryptionFactoryRef>,
) -> DeltaResult<()> {
    let expected: Vec<String> = full_table_data().iter().map(|s| s.to_string()).collect();
    run_modify_test(
        write_factory,
        read_factory,
        |uri, factory| Box::pin(optimize_table_compact(uri, factory)),
        expected,
    )
    .await
}

async fn run_optimize_z_order(
    write_factory: EncryptionFactoryRef,
    read_factory: Option<&EncryptionFactoryRef>,
) -> DeltaResult<()> {
    let expected: Vec<String> = full_table_data().iter().map(|s| s.to_string()).collect();
    run_modify_test(
        write_factory,
        read_factory,
        |uri, factory| Box::pin(optimize_table_z_order(uri, factory)),
        expected,
    )
    .await
}

async fn run_update(
    write_factory: EncryptionFactoryRef,
    read_factory: Option<&EncryptionFactoryRef>,
) -> DeltaResult<()> {
    let expected: Vec<String> = full_table_data()
        .iter()
        .map(|s| s.replace("| 1   |", "| 100 |"))
        .collect();
    run_modify_test(
        write_factory,
        read_factory,
        |uri, factory| Box::pin(update_table(uri, factory)),
        expected,
    )
    .await
}

async fn run_delete(
    write_factory: EncryptionFactoryRef,
    read_factory: Option<&EncryptionFactoryRef>,
) -> DeltaResult<()> {
    let expected: Vec<String> = full_table_data()
        .iter()
        .filter(|s| !s.contains("| 2   |"))
        .map(|s| s.to_string())
        .collect();
    run_modify_test(
        write_factory,
        read_factory,
        |uri, factory| Box::pin(delete_from_table(uri, factory)),
        expected,
    )
    .await
}

async fn run_merge(
    write_factory: EncryptionFactoryRef,
    read_factory: Option<&EncryptionFactoryRef>,
) -> DeltaResult<()> {
    let expected: Vec<String> = vec![
        "+-----+--------+----------------------------+",
        "| int | string | timestamp                  |",
        "+-----+--------+----------------------------+",
        "| 10  | A      | 1970-01-01T00:08:20.012305 |",
        "| 10  | A      | 1970-01-01T00:08:20.012305 |",
        "+-----+--------+----------------------------+",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    run_modify_test(
        write_factory,
        read_factory,
        |uri, factory| Box::pin(merge_table(uri, factory)),
        expected,
    )
    .await
}

macro_rules! kms_encryption_tests {
    ($ok_name:ident, $no_decryptor_name:ident, $runner:ident) => {
        #[tokio::test]
        async fn $ok_name() {
            let factory = mock_kms_factory();
            $runner(Arc::clone(&factory), Some(&factory))
                .await
                .expect("KMS-crypto test failed");
        }

        #[tokio::test]
        async fn $no_decryptor_name() {
            let factory = mock_kms_factory();
            let result = $runner(factory, None).await;
            assert!(result.is_err(), "expected read without decryptor to fail");
        }
    };
}

kms_encryption_tests!(
    test_create_and_read_kms,
    test_create_and_read_kms_no_decryptor,
    run_create_and_read
);
kms_encryption_tests!(
    test_optimize_compact_kms,
    test_optimize_compact_kms_no_decryptor,
    run_optimize_compact
);
kms_encryption_tests!(
    test_optimize_z_order_kms,
    test_optimize_z_order_kms_no_decryptor,
    run_optimize_z_order
);
kms_encryption_tests!(test_update_kms, test_update_kms_no_decryptor, run_update);
kms_encryption_tests!(test_delete_kms, test_delete_kms_no_decryptor, run_delete);
kms_encryption_tests!(test_merge_kms, test_merge_kms_no_decryptor, run_merge);

#[tokio::test]
async fn test_create_and_read_wrong_kms() {
    let write_factory = mock_kms_factory();
    let wrong_read_factory = mock_kms_factory();
    let result = run_create_and_read(write_factory, Some(&wrong_read_factory)).await;
    assert!(result.is_err(), "expected read with wrong KMS to fail");
}

#[tokio::test]
async fn test_column_keys_and_plaintext_footer() -> DeltaResult<()> {
    let factory: EncryptionFactoryRef = Arc::new(
        MockKmsClient::new()
            .with_plaintext_footer(true)
            .with_column_keys(["int", "string"]),
    );

    run_create_and_read(Arc::clone(&factory), Some(&factory)).await?;

    let wrong = mock_kms_factory();
    assert!(
        run_create_and_read(factory, Some(&wrong)).await.is_err(),
        "expected wrong KMS to fail reading encrypted columns"
    );
    Ok(())
}

#[tokio::test]
async fn test_replace_where_overwrite_with_encryption() -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let table = create_table(uri, "replace_where", &factory).await?;
    let replacement = RecordBatch::try_new(
        get_table_schema(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(StringArray::from(vec!["REPLACED"])),
            Arc::new(TimestampMicrosecondArray::from(vec![1000000012])),
        ],
    )?;

    let table = table
        .write(vec![replacement])
        .with_save_mode(SaveMode::Overwrite)
        .with_replace_where(col("int").eq(lit(1)))
        .await?;

    let (_table, stream) = table.scan_table().await?;
    let batches = collect_sendable_stream(stream).await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    // 22 initial rows minus two rows with int=1 plus one replacement row.
    assert_eq!(total_rows, 21);

    assert!(
        read_table(uri, None).await.is_err(),
        "rewritten files from replaceWhere must still be encrypted"
    );
    Ok(())
}

#[tokio::test]
async fn test_datafusion_table_provider_scan_and_insert_into() -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let table = table_with_crypto(uri, &factory)?
        .create()
        .with_columns(vec![
            StructField::new(
                "id".to_string(),
                DataType::Primitive(PrimitiveType::Integer),
                false,
            ),
            StructField::new(
                "val".to_string(),
                DataType::Primitive(PrimitiveType::String),
                true,
            ),
        ])
        .await?;

    let ctx = SessionContext::new();
    ctx.register_table("enc_tbl", table.table_provider().await?)?;
    ctx.sql("INSERT INTO enc_tbl VALUES (1, 'a'), (2, 'b')")
        .await?
        .collect()
        .await?;

    // Re-open with the same KMS factory and query via SQL.
    let mut reopened = table_with_crypto(uri, &factory)?;
    reopened.load().await?;
    let ctx2 = SessionContext::new();
    ctx2.register_table("enc_tbl", reopened.table_provider().await?)?;
    let batches = ctx2
        .sql("SELECT id, val FROM enc_tbl ORDER BY id")
        .await?
        .collect()
        .await?;
    let expected = [
        "+----+-----+",
        "| id | val |",
        "+----+-----+",
        "| 1  | a   |",
        "| 2  | b   |",
        "+----+-----+",
    ];
    assert_batches_sorted_eq!(&expected, &batches);

    // Reading without the factory must fail because INSERT INTO encrypted the file.
    assert!(read_table(uri, None).await.is_err());
    Ok(())
}

#[tokio::test]
async fn test_record_batch_and_json_writers_with_encryption() -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let mut table = table_with_crypto(uri, &factory)?
        .create()
        .with_columns(vec![
            StructField::new(
                "id".to_string(),
                DataType::Primitive(PrimitiveType::Integer),
                false,
            ),
            StructField::new(
                "name".to_string(),
                DataType::Primitive(PrimitiveType::String),
                true,
            ),
        ])
        .await?;

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", ArrowDataType::Int32, false),
        Field::new("name", ArrowDataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec!["alice", "bob"])),
        ],
    )?;

    let mut rb_writer = RecordBatchWriter::for_table(&table)?;
    rb_writer.write(batch).await?;
    rb_writer.flush_and_commit(&mut table).await?;

    let mut json_writer = JsonWriter::for_table(&table)?;
    json_writer
        .write(vec![json!({"id": 3, "name": "carol"})])
        .await?;
    json_writer.flush_and_commit(&mut table).await?;

    let batches = read_table(uri, Some(&factory)).await?;
    let expected = [
        "+----+-------+",
        "| id | name  |",
        "+----+-------+",
        "| 1  | alice |",
        "| 2  | bob   |",
        "| 3  | carol |",
        "+----+-------+",
    ];
    assert_batches_sorted_eq!(&expected, &batches);

    assert!(read_table(uri, None).await.is_err());
    Ok(())
}

#[tokio::test]
async fn test_cdf_scan_with_encryption() -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let table = table_with_crypto(uri, &factory)?
        .create()
        .with_columns(get_table_columns())
        .with_configuration_property(TableProperty::EnableChangeDataFeed, Some("true"))
        .await?;

    let table = table.write(vec![get_table_batches()]).await?;
    let (table, _) = table
        .update()
        .with_predicate(col("int").eq(lit(1)))
        .with_update("int", "100")
        .await?;

    let cdf_builder = table.scan_cdf().with_starting_version(0);
    let provider = DeltaCdfTableProvider::try_new(cdf_builder)?;
    let ctx = SessionContext::new();
    let batches = ctx.read_table(Arc::new(provider))?.collect().await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    // 11 initial inserts + 1 update_preimage + 1 update_postimage.
    assert_eq!(total_rows, 13);

    // Without encryption factory, CDF scan must fail to read the encrypted files.
    let mut unencrypted_table = table_from_uri(uri)?;
    unencrypted_table.load().await?;
    let provider =
        DeltaCdfTableProvider::try_new(unencrypted_table.scan_cdf().with_starting_version(0))?;
    let ctx2 = SessionContext::new();
    assert!(
        ctx2.read_table(Arc::new(provider))?
            .collect()
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn test_add_and_drop_constraints_with_encryption() -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let table = create_table(uri, "constraints", &factory).await?;

    // Valid constraint must decrypt existing rows to validate and preserve encryption_factory.
    let table = table
        .add_constraint()
        .with_constraint("positive_int", "int > 0")
        .await?;
    assert!(table.encryption_factory().is_some());

    // Violated constraint on encrypted data must fail validation.
    let err = table
        .clone()
        .add_constraint()
        .with_constraint("too_large", "int > 5")
        .await
        .expect_err("expected constraint validation to reject existing rows");
    assert!(
        err.to_string().contains("too_large") || err.to_string().contains("invariant"),
        "expected constraint violation error, got: {err}"
    );

    // Dropping an existing constraint and ignoring a missing constraint both preserve encryption.
    let table = table
        .drop_constraints()
        .with_constraint("positive_int")
        .await?;
    assert!(table.encryption_factory().is_some());

    let table = table
        .drop_constraints()
        .with_constraint("does_not_exist")
        .with_raise_if_not_exists(false)
        .await?;
    assert!(table.encryption_factory().is_some());

    // Chained overwrite on the returned table must still write encrypted files.
    let _table = table
        .write(vec![get_table_batches()])
        .with_save_mode(SaveMode::Overwrite)
        .await?;
    assert!(read_table(uri, Some(&factory)).await.is_ok());
    assert!(read_table(uri, None).await.is_err());
    Ok(())
}

#[tokio::test]
async fn test_metadata_operations_preserve_encryption() -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let table = table_with_crypto(uri, &factory)?
        .create()
        .with_columns(vec![
            StructField::new(
                "int".to_string(),
                DataType::Primitive(PrimitiveType::Integer),
                false,
            ),
            StructField::new(
                "string".to_string(),
                DataType::Primitive(PrimitiveType::String),
                true,
            ),
            StructField::new(
                "timestamp".to_string(),
                DataType::Primitive(PrimitiveType::TimestampNtz),
                true,
            ),
        ])
        .await?;
    let table = table.write(vec![get_table_batches()]).await?;
    let version_after_write = table.version().unwrap();

    let table = table
        .set_tbl_properties()
        .with_properties(HashMap::from([(
            "delta.appendOnly".to_string(),
            "false".to_string(),
        )]))
        .await?;
    assert!(table.encryption_factory().is_some());

    let table = table
        .add_feature()
        .with_feature(TableFeatures::ChangeDataFeed)
        .with_allow_protocol_versions_increase(true)
        .await?;
    assert!(table.encryption_factory().is_some());

    let table = table
        .add_columns()
        .with_fields(vec![StructField::new(
            "extra".to_string(),
            DataType::Primitive(PrimitiveType::String),
            true,
        )])
        .await?;
    assert!(table.encryption_factory().is_some());

    let table = table
        .update_field_metadata()
        .with_field_name("string")
        .with_metadata(HashMap::from([(
            "comment".to_string(),
            MetadataValue::String("encrypted string".to_string()),
        )]))
        .await?;
    assert!(table.encryption_factory().is_some());

    let table = table.drop_column_not_null().with_column("int").await?;
    assert!(table.encryption_factory().is_some());

    let table = table
        .update_table_metadata()
        .with_update(TableMetadataUpdate {
            name: Some("encrypted_meta".to_string()),
            description: Some("metadata preservation test".to_string()),
        })
        .await?;
    assert!(table.encryption_factory().is_some());

    let table = table.generate().await?;
    assert!(table.encryption_factory().is_some());

    let (table, _) = table.filesystem_check().with_dry_run(true).await?;
    assert!(table.encryption_factory().is_some());

    let (table, _) = table.filesystem_check().with_dry_run(false).await?;
    assert!(table.encryption_factory().is_some());

    let (table, _) = table.vacuum().with_dry_run(true).await?;
    assert!(table.encryption_factory().is_some());

    let (table, _) = table.vacuum().with_dry_run(false).await?;
    assert!(table.encryption_factory().is_some());

    let (table, _) = table
        .restore()
        .with_version_to_restore(version_after_write)
        .await?;
    assert!(table.encryption_factory().is_some());

    // Chained overwrite after all metadata operations must still write encrypted files.
    let _table = table
        .write(vec![get_table_batches()])
        .with_save_mode(SaveMode::Overwrite)
        .await?;
    let batches = read_table(uri, Some(&factory)).await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 11);
    assert!(
        read_table(uri, None).await.is_err(),
        "files written after chained metadata operations must remain encrypted"
    );
    Ok(())
}

#[tokio::test]
async fn test_blind_delta_table_with_encryption() -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let _table = table_with_crypto(uri, &factory)?
        .create()
        .with_columns(vec![
            StructField::new(
                "id".to_string(),
                DataType::Primitive(PrimitiveType::Integer),
                false,
            ),
            StructField::new(
                "val".to_string(),
                DataType::Primitive(PrimitiveType::String),
                true,
            ),
        ])
        .await?;

    let mut blind = BlindDeltaTable::try_new(uri)
        .await?
        .with_encryption_factory(Arc::clone(&factory), None);
    assert!(blind.encryption_factory().is_some());

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", ArrowDataType::Int32, false),
        Field::new("val", ArrowDataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![10, 20])),
            Arc::new(StringArray::from(vec!["x", "y"])),
        ],
    )?;

    let mut writer = RecordBatchWriter::for_blind_appends(&blind)?;
    writer.write(batch).await?;
    let adds = writer.flush().await?;
    blind.commit(adds).await?;

    let batches = read_table(uri, Some(&factory)).await?;
    let expected = [
        "+----+-----+",
        "| id | val |",
        "+----+-----+",
        "| 10 | x   |",
        "| 20 | y   |",
        "+----+-----+",
    ];
    assert_batches_sorted_eq!(&expected, &batches);
    assert!(read_table(uri, None).await.is_err());
    Ok(())
}

#[tokio::test]
async fn test_partitioned_table_relative_paths_match_across_write_scan_and_cdf() -> DeltaResult<()>
{
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let table = table_with_crypto(uri, &factory)?
        .create()
        .with_columns(vec![
            StructField::new(
                "part".to_string(),
                DataType::Primitive(PrimitiveType::String),
                false,
            ),
            StructField::new(
                "val".to_string(),
                DataType::Primitive(PrimitiveType::Integer),
                false,
            ),
        ])
        .with_partition_columns(["part"])
        .with_configuration_property(TableProperty::EnableChangeDataFeed, Some("true"))
        .await?;

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("part", ArrowDataType::Utf8, false),
        Field::new("val", ArrowDataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["alpha", "beta gamma"])),
            Arc::new(Int32Array::from(vec![1, 2])),
        ],
    )?;

    let table = table.write(vec![batch]).await?;
    let batches = read_table(uri, Some(&factory)).await?;
    let expected = [
        "+------------+-----+",
        "| part       | val |",
        "+------------+-----+",
        "| alpha      | 1   |",
        "| beta gamma | 2   |",
        "+------------+-----+",
    ];
    assert_batches_sorted_eq!(&expected, &batches);

    let cdf_provider = DeltaCdfTableProvider::try_new(table.scan_cdf().with_starting_version(0))?;
    let ctx = SessionContext::new();
    let cdf_batches = ctx.read_table(Arc::new(cdf_provider))?.collect().await?;
    let total_cdf_rows: usize = cdf_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_cdf_rows, 2);
    Ok(())
}

#[tokio::test]
async fn test_create_merge_plan_with_encryption() -> DeltaResult<()> {
    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let table = create_table(uri, "merge_plan", &factory).await?;
    let snapshot = table.snapshot()?.snapshot().clone();
    let log_store = table.log_store();
    let session = create_session().state();

    let plan = create_merge_plan(
        &log_store,
        OptimizeType::Compact,
        &snapshot,
        &[],
        None,
        DeltaWriterProperties::default(),
        session,
    )
    .await?
    .with_encryption_factory(Arc::clone(&factory), None);

    let metrics = plan
        .execute(log_store, &snapshot, 1, None, CommitProperties::default())
        .await?;
    assert_eq!(metrics.num_files_added, 1);
    assert_eq!(metrics.num_files_removed, 2);

    let batches = read_table(uri, Some(&factory)).await?;
    assert_batches_sorted_eq!(&full_table_data(), &batches);
    assert!(
        read_table(uri, None).await.is_err(),
        "compacted file from create_merge_plan must remain encrypted"
    );
    Ok(())
}

/// Encrypted Parquet files with deletion vectors must be readable via both the regular
/// DataFusion table scan (DV preflight + physical row filtering) and CDF scan, and must fail
/// when opened without valid decryption keys.
#[tokio::test]
async fn test_deletion_vectors_with_encryption() -> DeltaResult<()> {
    use delta_kernel::actions::deletion_vector_writer::{
        KernelDeletionVector, StreamingDeletionVectorWriter,
    };
    use deltalake_core::kernel::transaction::CommitBuilder;
    use deltalake_core::kernel::{Action, Add, DeletionVectorDescriptor, StorageType};
    use deltalake_core::protocol::DeltaOperation;

    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let factory = mock_kms_factory();

    let table = table_with_crypto(uri, &factory)?
        .create()
        .with_columns(vec![StructField::new(
            "id".to_string(),
            DataType::Primitive(PrimitiveType::Integer),
            false,
        )])
        .with_configuration_property(TableProperty::EnableDeletionVectors, Some("true"))
        .with_configuration_property(TableProperty::EnableChangeDataFeed, Some("true"))
        .await?;

    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        ArrowDataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from_iter_values(0..6))])?;
    let table = table.write(vec![batch]).await?;

    // Write a deletion vector marking physical rows 1 and 4 as deleted.
    let dv_path = temp_dir.path().join("dv.bin");
    let mut dv_file = fs::File::create(&dv_path)?;
    let mut dv_writer = StreamingDeletionVectorWriter::new(&mut dv_file);
    let mut dv = KernelDeletionVector::new();
    dv.add_deleted_row_indexes([1, 4]);
    let written = dv_writer.write_deletion_vector(dv)?;
    dv_writer.finalize()?;

    let file_view = table
        .snapshot()?
        .log_data()
        .into_iter()
        .next()
        .expect("expected one active data file");
    let remove = file_view.remove_action(true);
    let add_with_dv = Add {
        path: file_view.path().to_string(),
        partition_values: HashMap::new(),
        size: file_view.size(),
        modification_time: file_view.modification_time(),
        data_change: true,
        stats: file_view.stats(),
        tags: None,
        deletion_vector: Some(DeletionVectorDescriptor {
            storage_type: StorageType::AbsolutePath,
            path_or_inline_dv: Url::from_file_path(&dv_path).unwrap().to_string(),
            offset: Some(written.offset as i32),
            size_in_bytes: written.size_in_bytes as i32,
            cardinality: 2,
        }),
        base_row_id: None,
        default_row_commit_version: None,
        clustering_provider: None,
    };

    CommitBuilder::default()
        .with_actions(vec![Action::Remove(remove), Action::Add(add_with_dv)])
        .build(
            Some(table.snapshot()?),
            table.log_store(),
            DeltaOperation::Delete { predicate: None },
        )
        .await?;

    // Reopen with valid KMS and verify regular scan filters out deleted rows 1 and 4.
    let mut table = table_with_crypto(uri, &factory)?;
    table.load().await?;
    let ctx = SessionContext::new();
    ctx.register_table("dv_enc", table.table_provider().await?)?;
    let batches = ctx
        .sql("SELECT id FROM dv_enc ORDER BY id")
        .await?
        .collect()
        .await?;
    assert_batches_sorted_eq!(
        [
            "+----+", "| id |", "+----+", "| 0  |", "| 2  |", "| 3  |", "| 5  |", "+----+",
        ],
        &batches
    );

    // Verify CDF scan on the DV commit (version 2) emits the 2 deleted rows.
    let cdf_builder = table.scan_cdf().with_starting_version(2);
    let provider = DeltaCdfTableProvider::try_new(cdf_builder)?;
    ctx.register_table("dv_enc_cdf", Arc::new(provider))?;
    let cdf_batches = ctx
        .sql("SELECT id, _change_type FROM dv_enc_cdf")
        .await?
        .collect()
        .await?;
    assert_batches_sorted_eq!(
        [
            "+----+--------------+",
            "| id | _change_type |",
            "+----+--------------+",
            "| 1  | delete       |",
            "| 4  | delete       |",
            "+----+--------------+",
        ],
        &cdf_batches
    );

    // Without valid decryption keys, both regular scan and CDF scan must fail.
    let mut wrong_kms_table = table_with_crypto(uri, &mock_kms_factory())?;
    wrong_kms_table.load().await?;
    let ctx2 = SessionContext::new();
    ctx2.register_table("dv_wrong", wrong_kms_table.table_provider().await?)?;
    let wrong_scan: datafusion::error::Result<_> =
        async { ctx2.sql("SELECT id FROM dv_wrong").await?.collect().await }.await;
    assert!(wrong_scan.is_err());

    let wrong_cdf =
        DeltaCdfTableProvider::try_new(wrong_kms_table.scan_cdf().with_starting_version(2))?;
    let wrong_cdf_scan: datafusion::error::Result<_> =
        async { ctx2.read_table(Arc::new(wrong_cdf))?.collect().await }.await;
    assert!(wrong_cdf_scan.is_err());

    Ok(())
}

/// Mock [`EncryptionFactory`] that enforces a required `key_id` entry in
/// [`EncryptionFactoryOptions`] on every encrypt and decrypt call.
#[derive(Debug, Default)]
struct OptionsRequiredKmsClient {
    inner: MockKmsClient,
    expected_key_id: String,
    encrypt_calls: Mutex<usize>,
    decrypt_calls: Mutex<usize>,
}

#[async_trait]
impl EncryptionFactory for OptionsRequiredKmsClient {
    async fn get_file_encryption_properties(
        &self,
        config: &EncryptionFactoryOptions,
        schema: &Arc<Schema>,
        file_path: &Path,
    ) -> datafusion::error::Result<Option<Arc<FileEncryptionProperties>>> {
        if config.options.get("key_id").map(String::as_str) != Some(self.expected_key_id.as_str()) {
            return Err(DataFusionError::Execution(format!(
                "missing or wrong key_id option on encrypt: {:?}",
                config.options
            )));
        }
        *self.encrypt_calls.lock().unwrap() += 1;
        self.inner
            .get_file_encryption_properties(config, schema, file_path)
            .await
    }

    async fn get_file_decryption_properties(
        &self,
        config: &EncryptionFactoryOptions,
        file_path: &Path,
    ) -> datafusion::error::Result<Option<Arc<FileDecryptionProperties>>> {
        if config.options.get("key_id").map(String::as_str) != Some(self.expected_key_id.as_str()) {
            return Err(DataFusionError::Execution(format!(
                "missing or wrong key_id option on decrypt: {:?}",
                config.options
            )));
        }
        *self.decrypt_calls.lock().unwrap() += 1;
        self.inner
            .get_file_decryption_properties(config, file_path)
            .await
    }
}

/// Custom [`EncryptionFactoryOptions`] passed to `with_encryption_factory` must be forwarded
/// consistently across writes, regular scans, DV preflight scans, and CDF scans.
#[tokio::test]
async fn test_encryption_factory_options_forwarded() -> DeltaResult<()> {
    use delta_kernel::actions::deletion_vector_writer::{
        KernelDeletionVector, StreamingDeletionVectorWriter,
    };
    use deltalake_core::kernel::transaction::CommitBuilder;
    use deltalake_core::kernel::{Action, Add, DeletionVectorDescriptor, StorageType};
    use deltalake_core::protocol::DeltaOperation;

    let temp_dir = TempDir::new().unwrap();
    let uri = temp_dir.path().to_str().unwrap();
    let url = Url::parse(&format!("file://{uri}")).unwrap();

    let kms = Arc::new(OptionsRequiredKmsClient {
        inner: MockKmsClient::new(),
        expected_key_id: "table-master-key-1".to_string(),
        encrypt_calls: Mutex::new(0),
        decrypt_calls: Mutex::new(0),
    });
    let factory: EncryptionFactoryRef = kms.clone();

    let mut options = EncryptionFactoryOptions::default();
    options
        .options
        .insert("key_id".to_string(), "table-master-key-1".to_string());

    let table = DeltaTableBuilder::from_url(url.clone())?
        .with_encryption_factory(Arc::clone(&factory), Some(options.clone()))
        .build()?
        .create()
        .with_columns(vec![StructField::new(
            "id".to_string(),
            DataType::Primitive(PrimitiveType::Integer),
            false,
        )])
        .with_configuration_property(TableProperty::EnableDeletionVectors, Some("true"))
        .with_configuration_property(TableProperty::EnableChangeDataFeed, Some("true"))
        .await?;

    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        ArrowDataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from_iter_values(0..4))])?;
    let table = table.write(vec![batch]).await?;
    assert_eq!(*kms.encrypt_calls.lock().unwrap(), 1);

    // Attach a deletion vector so both DV preflight and CDF DV paths exercise decryption options.
    let dv_path = temp_dir.path().join("dv.bin");
    let mut dv_file = fs::File::create(&dv_path)?;
    let mut dv_writer = StreamingDeletionVectorWriter::new(&mut dv_file);
    let mut dv = KernelDeletionVector::new();
    dv.add_deleted_row_indexes([2]);
    let written = dv_writer.write_deletion_vector(dv)?;
    dv_writer.finalize()?;

    let file_view = table
        .snapshot()?
        .log_data()
        .into_iter()
        .next()
        .expect("expected one active data file");
    let remove = file_view.remove_action(true);
    let add_with_dv = Add {
        path: file_view.path().to_string(),
        partition_values: HashMap::new(),
        size: file_view.size(),
        modification_time: file_view.modification_time(),
        data_change: true,
        stats: file_view.stats(),
        tags: None,
        deletion_vector: Some(DeletionVectorDescriptor {
            storage_type: StorageType::AbsolutePath,
            path_or_inline_dv: Url::from_file_path(&dv_path).unwrap().to_string(),
            offset: Some(written.offset as i32),
            size_in_bytes: written.size_in_bytes as i32,
            cardinality: 1,
        }),
        base_row_id: None,
        default_row_commit_version: None,
        clustering_provider: None,
    };
    CommitBuilder::default()
        .with_actions(vec![Action::Remove(remove), Action::Add(add_with_dv)])
        .build(
            Some(table.snapshot()?),
            table.log_store(),
            DeltaOperation::Delete { predicate: None },
        )
        .await?;

    // Reopen by forwarding `(factory, options)` from `table.encryption_factory()`, verifying
    // both `DeltaTable` and `BlindDeltaTable` accessors expose the configured options.
    let (accessor_factory, accessor_options) = table
        .encryption_factory()
        .expect("expected encryption factory and options on table");
    assert_eq!(accessor_options, &options);

    let blind = BlindDeltaTable::try_new(uri)
        .await?
        .with_encryption_factory(Arc::clone(accessor_factory), Some(accessor_options.clone()));
    assert_eq!(
        blind.encryption_factory().map(|(_, opts)| opts),
        Some(&options)
    );

    // Regular scan + DV preflight with matching options must succeed.
    let mut reopened = DeltaTableBuilder::from_url(url.clone())?
        .with_encryption_factory(Arc::clone(accessor_factory), Some(accessor_options.clone()))
        .build()?;
    reopened.load().await?;
    let ctx = SessionContext::new();
    ctx.register_table("opts_tbl", reopened.table_provider().await?)?;
    let batches = ctx
        .sql("SELECT id FROM opts_tbl ORDER BY id")
        .await?
        .collect()
        .await?;
    assert_batches_sorted_eq!(
        [
            "+----+", "| id |", "+----+", "| 0  |", "| 1  |", "| 3  |", "+----+",
        ],
        &batches
    );

    // CDF scan with matching options must succeed.
    let provider = DeltaCdfTableProvider::try_new(reopened.scan_cdf().with_starting_version(2))?;
    ctx.register_table("opts_cdf", Arc::new(provider))?;
    let cdf_batches = ctx
        .sql("SELECT id, _change_type FROM opts_cdf")
        .await?
        .collect()
        .await?;
    assert_batches_sorted_eq!(
        [
            "+----+--------------+",
            "| id | _change_type |",
            "+----+--------------+",
            "| 2  | delete       |",
            "+----+--------------+",
        ],
        &cdf_batches
    );
    assert!(*kms.decrypt_calls.lock().unwrap() > 0);

    // Opening the same factory with `None` options must fail on scan and CDF.
    let mut missing_opts = DeltaTableBuilder::from_url(url)?
        .with_encryption_factory(Arc::clone(&factory), None)
        .build()?;
    missing_opts.load().await?;
    let ctx2 = SessionContext::new();
    ctx2.register_table("missing_opts", missing_opts.table_provider().await?)?;
    let scan_res: datafusion::error::Result<_> = async {
        ctx2.sql("SELECT id FROM missing_opts")
            .await?
            .collect()
            .await
    }
    .await;
    assert!(scan_res.is_err());

    let bad_cdf = DeltaCdfTableProvider::try_new(missing_opts.scan_cdf().with_starting_version(2))?;
    let cdf_res: datafusion::error::Result<_> =
        async { ctx2.read_table(Arc::new(bad_cdf))?.collect().await }.await;
    assert!(cdf_res.is_err());

    Ok(())
}
