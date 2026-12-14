from fastembed import TextEmbedding


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingService:
    def __init__(self, models_dir):
        self.models_dir = models_dir
        self._model = None

    @property
    def model_name(self) -> str:
        return MODEL_NAME

    def _get_model(self):
        if self._model is None:
            self._model = TextEmbedding(
                model_name=MODEL_NAME,
                cache_dir=str(self.models_dir),
            )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._get_model().embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
