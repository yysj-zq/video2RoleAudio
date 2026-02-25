from __future__ import annotations

from src.server import create_app

app = create_app()


if __name__ == "__main__":
    import uvicorn
    from src.config import Config

    cfg = Config.load("config.yaml")
    uvicorn.run("app:app", host=cfg.api_host, port=cfg.api_port, reload=False)

