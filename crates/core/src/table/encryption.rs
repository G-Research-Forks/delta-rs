//! Internal feature-agnostic wrapper for optional table-level Parquet encryption configuration.

#[cfg(feature = "encryption")]
use std::sync::Arc;

#[cfg(feature = "encryption")]
use arrow_schema::SchemaRef;
#[cfg(feature = "encryption")]
use datafusion::config::EncryptionFactoryOptions;
#[cfg(feature = "datafusion")]
use datafusion::datasource::physical_plan::ParquetSource;
#[cfg(feature = "datafusion")]
use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
#[cfg(feature = "encryption")]
use datafusion::execution::parquet_encryption::EncryptionFactory;
#[cfg(feature = "datafusion")]
use object_store::path::Path;
#[cfg(feature = "datafusion")]
use parquet::arrow::arrow_reader::ArrowReaderOptions;
#[cfg(feature = "encryption")]
use parquet::encryption::decrypt::FileDecryptionProperties;
#[cfg(feature = "encryption")]
use parquet::encryption::encrypt::FileEncryptionProperties;

use crate::datafile::DeltaWriterProperties;
#[cfg(feature = "datafusion")]
use crate::errors::DeltaResult;

/// Carries optional client-supplied Parquet encryption configuration across [`crate::DeltaTable`],
/// operation builders, and DataFusion read/write paths without scattering feature flags across
/// call sites.
///
/// Compiles to a zero-sized type unless the `encryption` feature is enabled.
#[derive(Clone, Default)]
pub(crate) struct TableEncryption {
    #[cfg(feature = "encryption")]
    factory: Option<Arc<dyn EncryptionFactory>>,
    #[cfg(feature = "encryption")]
    options: EncryptionFactoryOptions,
}

impl std::fmt::Debug for TableEncryption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(feature = "encryption")]
        {
            f.debug_struct("TableEncryption")
                .field("configured", &self.factory.is_some())
                .field("has_options", &!self.options.options.is_empty())
                .finish()
        }
        #[cfg(not(feature = "encryption"))]
        {
            f.debug_struct("TableEncryption").finish()
        }
    }
}

impl TableEncryption {
    /// Construct an empty (unencrypted) configuration.
    pub(crate) fn none() -> Self {
        Self::default()
    }

    #[cfg(feature = "encryption")]
    pub(crate) fn from_factory(
        factory: Arc<dyn EncryptionFactory>,
        options: Option<EncryptionFactoryOptions>,
    ) -> Self {
        Self {
            factory: Some(factory),
            options: options.unwrap_or_default(),
        }
    }

    #[cfg(feature = "encryption")]
    pub(crate) fn factory(
        &self,
    ) -> Option<(&Arc<dyn EncryptionFactory>, &EncryptionFactoryOptions)> {
        self.factory
            .as_ref()
            .map(|factory| (factory, &self.options))
    }

    #[cfg(feature = "datafusion")]
    pub(crate) fn is_configured(&self) -> bool {
        #[cfg(feature = "encryption")]
        {
            self.factory.is_some()
        }
        #[cfg(not(feature = "encryption"))]
        {
            false
        }
    }

    /// Apply write-side Parquet encryption properties to `writer_properties`, if configured.
    pub(crate) fn apply_to_writer_properties(
        &self,
        writer_properties: DeltaWriterProperties,
    ) -> DeltaWriterProperties {
        #[cfg(feature = "encryption")]
        {
            crate::operations::write::encryption::apply_encryption_factory(
                writer_properties,
                self.factory.as_ref(),
                Some(self.options.clone()),
            )
        }
        #[cfg(not(feature = "encryption"))]
        {
            writer_properties
        }
    }
}

#[cfg(feature = "encryption")]
fn table_relative_path(file_path: &Path, table_root_prefix: &Path) -> Path {
    file_path
        .prefix_match(table_root_prefix)
        .map(Path::from_iter)
        .unwrap_or_else(|| file_path.clone())
}

/// Adapts an [`EncryptionFactory`] so object-store paths under `table_root_prefix` are
/// normalized to table-relative paths, matching the paths passed on the write side.
/// Paths outside `table_root_prefix` (for example external files) are forwarded unchanged.
#[cfg(feature = "encryption")]
#[derive(Debug)]
struct TableRelativeEncryptionFactory {
    inner: Arc<dyn EncryptionFactory>,
    table_root_prefix: Path,
}

#[cfg(feature = "encryption")]
#[async_trait::async_trait]
impl EncryptionFactory for TableRelativeEncryptionFactory {
    async fn get_file_encryption_properties(
        &self,
        config: &EncryptionFactoryOptions,
        schema: &SchemaRef,
        file_path: &Path,
    ) -> datafusion::common::Result<Option<Arc<FileEncryptionProperties>>> {
        let path = table_relative_path(file_path, &self.table_root_prefix);
        self.inner
            .get_file_encryption_properties(config, schema, &path)
            .await
    }

    async fn get_file_decryption_properties(
        &self,
        config: &EncryptionFactoryOptions,
        file_path: &Path,
    ) -> datafusion::common::Result<Option<Arc<FileDecryptionProperties>>> {
        let path = table_relative_path(file_path, &self.table_root_prefix);
        self.inner
            .get_file_decryption_properties(config, &path)
            .await
    }
}

#[cfg(feature = "datafusion")]
impl TableEncryption {
    /// Return a view of `self` whose factory receives paths relative to `table_root_prefix`,
    /// falling back to the raw object-store path when a file lies outside the table root.
    pub(crate) fn for_table_root(&self, table_root_prefix: Option<&Path>) -> Self {
        #[cfg(feature = "encryption")]
        {
            match (&self.factory, table_root_prefix) {
                (Some(factory), Some(prefix)) if !prefix.as_ref().is_empty() => Self {
                    factory: Some(Arc::new(TableRelativeEncryptionFactory {
                        inner: Arc::clone(factory),
                        table_root_prefix: prefix.clone(),
                    })),
                    options: self.options.clone(),
                },
                _ => self.clone(),
            }
        }
        #[cfg(not(feature = "encryption"))]
        {
            let _ = table_root_prefix;
            Self::default()
        }
    }

    /// Attach the encryption factory and options to `source` so DataFusion decrypts the files it
    /// reads.
    pub(crate) fn apply_to_parquet_source(&self, source: ParquetSource) -> ParquetSource {
        #[cfg(feature = "encryption")]
        {
            match &self.factory {
                Some(factory) => {
                    let mut pq_options = source.table_parquet_options().clone();
                    pq_options.crypto.factory_options = self.options.clone();
                    source
                        .with_table_parquet_options(pq_options)
                        .with_encryption_factory(Arc::clone(factory))
                }
                None => source,
            }
        }
        #[cfg(not(feature = "encryption"))]
        {
            source
        }
    }

    #[cfg(feature = "encryption")]
    async fn file_decryption_properties(
        &self,
        file_path: &Path,
    ) -> DeltaResult<Option<Arc<FileDecryptionProperties>>> {
        let Some(factory) = &self.factory else {
            return Ok(None);
        };
        Ok(factory
            .get_file_decryption_properties(&self.options, file_path)
            .await?)
    }

    /// Add decryption properties for `file_path` to `options`, for reading a file's metadata
    /// outside a [`ParquetSource`].
    pub(crate) async fn reader_options(
        &self,
        options: ArrowReaderOptions,
        file_path: &Path,
    ) -> DeltaResult<ArrowReaderOptions> {
        #[cfg(feature = "encryption")]
        {
            Ok(match self.file_decryption_properties(file_path).await? {
                Some(properties) => options.with_file_decryption_properties(properties),
                None => options,
            })
        }
        #[cfg(not(feature = "encryption"))]
        {
            let _ = file_path;
            Ok(options)
        }
    }

    /// Give `reader` the decryption properties for `file_path`, for fetching a file's footer
    /// outside a [`ParquetSource`].
    pub(crate) async fn metadata_reader<'a>(
        &self,
        reader: DFParquetMetadata<'a>,
        file_path: &Path,
    ) -> DeltaResult<DFParquetMetadata<'a>> {
        #[cfg(feature = "encryption")]
        {
            Ok(
                reader
                    .with_decryption_properties(self.file_decryption_properties(file_path).await?),
            )
        }
        #[cfg(not(feature = "encryption"))]
        {
            let _ = file_path;
            Ok(reader)
        }
    }
}

#[cfg(all(test, feature = "encryption"))]
mod tests {
    use super::*;

    #[test]
    fn test_table_relative_path() {
        let root = Path::from_url_path("/tmp/my%20dir/tbl/").unwrap();

        let file = Path::from_url_path("/tmp/my%20dir/tbl/part-00000.parquet").unwrap();
        assert_eq!(
            table_relative_path(&file, &root),
            Path::from("part-00000.parquet")
        );

        let partitioned =
            Path::from_url_path("/tmp/my%20dir/tbl/p=foo%20bar/part-00000.parquet").unwrap();
        assert_eq!(
            table_relative_path(&partitioned, &root),
            Path::from("p=foo bar/part-00000.parquet")
        );

        let external = Path::from_url_path("/other/bucket/part-00000.parquet").unwrap();
        assert_eq!(table_relative_path(&external, &root), external);

        let empty_root = Path::from_url_path("/").unwrap();
        let top_level = Path::from("part-00000.parquet");
        assert_eq!(table_relative_path(&top_level, &empty_root), top_level);
    }
}
