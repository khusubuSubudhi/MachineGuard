
from fastapi import FastAPI

from app.routes import upload, history, analysis
from app.database.db import init_db


app = FastAPI(
    title="MachinaGuard API",
    description="Predictive Maintenance and Bearing Fault Detection System",
    version="1.0.0"
)

# Initialize database
init_db()

# Register API routes
app.include_router(upload.router)
app.include_router(history.router)
app.include_router(analysis.router)


@app.get("/")
def home():
    return {
        "message": "Welcome to MachinaGuard API",
        "status": "running"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "MachinaGuard Backend"
    }
