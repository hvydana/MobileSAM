import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_dir: str = os.environ.get("MODEL_DIR", "./models")
    encoder_model: str = "mobile_sam_encoder.onnx"
    decoder_model: str = "mobile_sam_decoder.onnx"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    # Image processing
    img_size: int = 1024

    class Config:
        env_prefix = "SAM_"


settings = Settings()
