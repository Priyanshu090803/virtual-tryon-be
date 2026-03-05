from fastapi import Depends
from sqlalchemy.orm import Session
from utils.database import get_db

def get_db_session(db: Session = Depends(get_db)):
    """Yields a database session"""
    return db
