"""Domain errors translated into safe API responses later in the workflow."""


class ModelArtifactMissingError(RuntimeError):
    """Raised when a required trained-model artifact is unavailable."""


class InvalidModelInputError(ValueError):
    """Raised when a request does not contain the trained model's required fields."""
