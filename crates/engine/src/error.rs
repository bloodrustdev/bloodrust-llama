use std::fmt;

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug)]
pub enum EngineError {
    Gguf(gguf::GgufError),
    UnsupportedArch(String),
    MissingTensor(String),
    BadTensorShape { name: String, detail: String },
    UnsupportedWeightType(gguf::GgmlType),
    ContextExceeded { need: usize, max: usize },
    InvalidConfig(&'static str),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Gguf(e) => write!(f, "{e}"),
            EngineError::UnsupportedArch(a) => write!(f, "unsupported architecture: {a}"),
            EngineError::MissingTensor(n) => write!(f, "missing tensor: {n}"),
            EngineError::BadTensorShape { name, detail } => {
                write!(f, "bad shape for {name}: {detail}")
            }
            EngineError::UnsupportedWeightType(t) => write!(f, "unsupported weight type: {t:?}"),
            EngineError::ContextExceeded { need, max } => {
                write!(f, "context length exceeded (need {need}, max {max})")
            }
            EngineError::InvalidConfig(msg) => write!(f, "invalid model config: {msg}"),
        }
    }
}

impl std::error::Error for EngineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            EngineError::Gguf(e) => Some(e),
            _ => None,
        }
    }
}

impl From<gguf::GgufError> for EngineError {
    fn from(e: gguf::GgufError) -> Self {
        EngineError::Gguf(e)
    }
}
