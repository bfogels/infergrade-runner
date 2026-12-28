use crate::{errors::RunnerError, PairedToken};
use std::sync::Mutex;

/// Keeps the token, its Hub and its runner as one item.
pub trait TokenStore {
    fn save_runner_token(&self, token: &PairedToken) -> Result<(), RunnerError>;
    /// An error where something is stored that is no such item. Nothing is changed then.
    fn load_runner_token(&self) -> Result<Option<PairedToken>, RunnerError>;
    fn clear_runner_token(&self) -> Result<bool, RunnerError>;
}

#[derive(Default)]
pub struct MemoryTokenStore {
    token: Mutex<Option<PairedToken>>,
}

impl TokenStore for MemoryTokenStore {
    fn save_runner_token(&self, token: &PairedToken) -> Result<(), RunnerError> {
        *self.token.lock().map_err(|_| {
            RunnerError::new("token_store_unavailable", "token store lock failed")
        })? = Some(token.clone());
        Ok(())
    }

    fn load_runner_token(&self) -> Result<Option<PairedToken>, RunnerError> {
        Ok(self
            .token
            .lock()
            .map_err(|_| RunnerError::new("token_store_unavailable", "token store lock failed"))?
            .clone())
    }

    fn clear_runner_token(&self) -> Result<bool, RunnerError> {
        let mut token = self
            .token
            .lock()
            .map_err(|_| RunnerError::new("token_store_unavailable", "token store lock failed"))?;
        let removed = token.is_some();
        *token = None;
        Ok(removed)
    }
}
