class ModelUnavailableError(RuntimeError):
    """An optional model backend is not installed in this deployment.

    The slim runtime image ships only the scikit-learn classifiers. Transformer
    models remain available locally when the ``notebooks`` dependency group is
    installed; the API maps this error to HTTP 503 instead of a generic 500.
    """
