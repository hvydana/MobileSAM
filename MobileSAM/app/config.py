import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SAM_")

    model_dir: str = os.environ.get("MODEL_DIR", "./models")
    encoder_model: str = "mobile_sam_encoder.onnx"
    decoder_model: str = "mobile_sam_decoder.onnx"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    img_size: int = 1024


settings = Settings()
