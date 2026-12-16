"""Launch the TrainingChestBot web server."""

import uvicorn


if __name__ == "__main__":
    uvicorn.run("chess_bot.server:app", host="127.0.0.1", port=8000, reload=False)
