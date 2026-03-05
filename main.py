from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import RedirectResponse
from utils.database import Base, engine
from api.routes import profile, tryon, jobs, debug

# Create database tables (sync)
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Virtual Try-On API",
    description="Backend AI Pipeline for Virtual Try-On",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(profile.router, prefix="/api", tags=["Profile"])
app.include_router(tryon.router, prefix="/api", tags=["Try-On"])
app.include_router(jobs.router, prefix="/api", tags=["Jobs"])
app.include_router(debug.router, prefix="/api", tags=["Debug"])

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/", include_in_schema=False)
def read_root():
    return RedirectResponse(url="/docs")
