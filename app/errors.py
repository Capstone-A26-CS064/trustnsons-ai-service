class GenerationError(Exception):
    """Error pembuatan gambar. status_code dipakai sebagai HTTP status ke klien."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code
