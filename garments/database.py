from sqlalchemy.orm import Session
from models.domain import Garment
from models.schemas import GarmentResponse
import uuid

# Example Database Initialization & Mocks
def initialize_garment_db_mock(db: Session):
    """
    Simulates a populated garment database pre-normalized to 1024x2048 space.
    """
    g1 = Garment(
        id=f"garm_mock_001",
        name="Basic White T-Shirt",
        texture_url="https://vt-storage-mock.s3.amazonaws.com/garments/white_tshirt_texture.png",
        mask_url="https://vt-storage-mock.s3.amazonaws.com/garments/white_tshirt_mask.png",
        anchors={
            "shoulder_left": (350, 420),
            "shoulder_right": (674, 420),
            "chest_center": (512, 580),
            "waist_center": (512, 850),
            "scale_reference": 100 # Original logic in cm
        }
    )
    db.add(g1)
    db.commit()
    return g1.id

def get_garment_by_id(db: Session, garment_id: str) -> Garment:
    garment = db.query(Garment).filter(Garment.id == garment_id).first()
    if not garment:
        raise ValueError("Garment not found")
    return garment
