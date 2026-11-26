//! Internal feature-agnostic wrapper for optional table-level Parquet encryption configuration.

#[cfg(all(feature = "datafusion", feature = "encryption"))]
use std::sync::Arc;

#[cfg(all(feature = "datafusion", feature = "encryption"))]
use datafusion::config::EncryptionFactoryOptions;
#[cfg(feature = "datafusion")]
use datafusion::datasource::physical_plan::ParquetSource;
#[cfg(feature = "datafusion")]
use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
#[cfg(all(feature = "datafusion", feature = "encryption"))]
use datafusion::execution::parquet_encryption::EncryptionFactory;
#[cfg(feature = "datafusion")]
use object_store::path::Path;
#[cfg(feature = "datafusion")]
use parquet::arrow::arrow_reader::ArrowReaderOptions;
#[cfg(all(feature = "datafusion", feature = "encryption"))]
use parquet::encryption::decrypt::FileDecryptionProperties;

use crate::datafile::DeltaWriterProperties;
#[cfg(feature = "datafusion")]
use crate::errors::DeltaResult;

/// Carries optional client-supplied Parquet encryption configuration across [`crate::DeltaTable`],
/// operation builders, and DataFusion read/write paths without scattering feature flags across
/// call sites.
///
/// Compiles to a zero-sized type unless both `datafusion` and `encryption` features are enabled.
#[derive(Clone, Default)]
pub(crate) struct TableEncryption {
    #[cfg(all(feature = "datafusion", feature = "encryption"))]
    factory: Option<Arc<dyn EncryptionFactory>>,
}

impl std::fmt::Debug for TableEncryption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(all(feature = "datafusion", feature = "encryption"))]
        {
            f.debug_struct("TableEncryption")
                .field("configured", &self.factory.is_some())
                .finish()
        }
        #[cfg(not(all(feature = "datafusion", feature = "encryption")))]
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

    #[cfg(all(feature = "datafusion", feature = "encryption"))]
    pub(crate) fn from_factory(factory: Arc<dyn EncryptionFactory>) -> Self {
        Self {
            factory: Some(factory),
        }
    }

    #[cfg(all(feature = "datafusion", feature = "encryption"))]
    pub(crate) fn factory(&self) -> Option<&Arc<dyn EncryptionFactory>> {
        self.factory.as_ref()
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
        #[cfg(all(feature = "datafusion", feature = "encryption"))]
        {
            crate::operations::write::encryption::apply_encryption_factory(
                writer_properties,
                self.factory.as_ref(),
            )
        }
        #[cfg(not(all(feature = "datafusion", feature = "encryption")))]
        {
            writer_properties
        }
    }
}

#[cfg(feature = "datafusion")]
impl TableEncryption {
    /// Attach the encryption factory to `source` so DataFusion decrypts the files it reads.
    pub(crate) fn apply_to_parquet_source(&self, source: ParquetSource) -> ParquetSource {
        #[cfg(feature = "encryption")]
        {
            match &self.factory {
                Some(factory) => source.with_encryption_factory(Arc::clone(factory)),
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
            .get_file_decryption_properties(&EncryptionFactoryOptions::default(), file_path)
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
            Ok(reader
                .with_decryption_properties(self.file_decryption_properties(file_path).await?))
        }
        #[cfg(not(feature = "encryption"))]
        {
            let _ = file_path;
            Ok(reader)
        }
    }
}
