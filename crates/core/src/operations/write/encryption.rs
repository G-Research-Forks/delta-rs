//! Writer-side Parquet Modular Encryption support via a client-supplied
//! [`EncryptionFactory`].
//!
//! [`EncryptionFactoryLayer`] adapts any DataFusion `EncryptionFactory` to
//! [`WriterPropertiesLayer`].

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::config::EncryptionFactoryOptions;
use datafusion::execution::parquet_encryption::EncryptionFactory;
use parquet::file::properties::WriterPropertiesBuilder;

use crate::datafile::{DeltaWriterProperties, FileContext, WriterPropertiesLayer};
use crate::errors::{DeltaResult, DeltaTableError};

/// A [`WriterPropertiesLayer`] that requests per-file Parquet encryption properties from a
/// DataFusion [`EncryptionFactory`] using optional [`EncryptionFactoryOptions`].
///
/// The `file_path` passed to the factory is relative to the table root (matching read paths
/// normalized for table-local files). Refuses to write a plaintext file if the factory
/// returns `Ok(None)`.
#[derive(Clone)]
pub struct EncryptionFactoryLayer {
    encryption_factory: Arc<dyn EncryptionFactory>,
    options: EncryptionFactoryOptions,
}

impl std::fmt::Debug for EncryptionFactoryLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncryptionFactoryLayer")
            .field("encryption_factory", &self.encryption_factory)
            .field("has_options", &!self.options.options.is_empty())
            .finish()
    }
}

impl EncryptionFactoryLayer {
    /// Wrap `encryption_factory` as a per-file [`WriterPropertiesLayer`].
    pub fn new(
        encryption_factory: Arc<dyn EncryptionFactory>,
        options: Option<EncryptionFactoryOptions>,
    ) -> Self {
        Self {
            encryption_factory,
            options: options.unwrap_or_default(),
        }
    }
}

#[async_trait]
impl WriterPropertiesLayer for EncryptionFactoryLayer {
    async fn apply(
        &self,
        builder: WriterPropertiesBuilder,
        file: FileContext<'_>,
    ) -> DeltaResult<WriterPropertiesBuilder> {
        let encryption_props = self
            .encryption_factory
            .get_file_encryption_properties(&self.options, file.schema, file.path)
            .await?
            .ok_or_else(|| {
                DeltaTableError::Generic(format!(
                    "The EncryptionFactory returned no file encryption properties for '{}'; \
                     refusing to write a plaintext file",
                    file.path
                ))
            })?;
        Ok(builder.with_file_encryption_properties(encryption_props))
    }
}

/// Append an [`EncryptionFactoryLayer`] to `props` if `encryption_factory` is present.
pub fn apply_encryption_factory(
    props: DeltaWriterProperties,
    encryption_factory: Option<&Arc<dyn EncryptionFactory>>,
    options: Option<EncryptionFactoryOptions>,
) -> DeltaWriterProperties {
    match encryption_factory {
        Some(factory) => {
            props.with_layer(EncryptionFactoryLayer::new(Arc::clone(factory), options))
        }
        None => props,
    }
}
