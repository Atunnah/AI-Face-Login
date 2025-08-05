from __future__ import annotations

import numpy as np
from core.face_validator import FaceValidatorInput
from core.face_validator import FaceValidatorService
from adapters.detector import FaceDetector
from adapters.detector import FaceDetectorInput
from adapters.embedding import FaceEmbedding
from adapters.embedding import FaceEmbeddingInput
from adapters.landmark import FaceLandMark
from shared.base import BaseModel
from shared.base import BaseService
from shared.chromadb import ChromaDB
from shared.exceptions import FaceValidateException
from shared.logging import get_logger
from shared.settings import Settings
from shared.utils import _convert_str_to_list

logger = get_logger(__name__)


class CheckinInput(BaseModel):
    image: np.ndarray


class CheckinOutput(BaseModel):
    status: bool
    user_id: str


class CheckinService(BaseService):
    settings: Settings

    @property
    def _face_validator(self) -> FaceValidatorService:
        return FaceValidatorService(settings=self.settings)

    @property
    def _get_face_detector(self) -> FaceDetector:
        return FaceDetector(settings=self.settings)

    @property
    def _get_face_embedding(self) -> FaceEmbedding:
        return FaceEmbedding(settings=self.settings)

    @property
    def _get_face_landmark(self) -> FaceLandMark:
        return FaceLandMark(settings=self.settings)
    
    @property
    def _vector_db(self):
        return ChromaDB(settings=self.settings)

    def process(self, inputs: CheckinInput) -> CheckinOutput:
        # detect face
        try:
            det_output = self._get_face_detector.process(
                inputs=FaceDetectorInput(
                    image=inputs.image,
                ),
            )
        except Exception as e:
            logger.error(f'Failed to process face detection: {e}')
            raise e  # stop and display full error message

        # validate face
        try:
            val_output = self._face_validator.process(
                inputs=FaceValidatorInput(
                    image=inputs.image,
                    bboxes=np.array(det_output.bboxes),
                    kpss=np.array(det_output.kpss[0]),
                ),
            )
            if val_output.bboxes is None or len(val_output.bboxes) == 0 or \
                    val_output.kpss is None or len(val_output.kpss) == 0:
                raise FaceValidateException('Face not satisfied !!!')
        except Exception as e:
            logger.error(f'Failed to validate face: {e}')
            return CheckinOutput(status=False, user_id='')

        try:
            emb = self._get_face_embedding.process(
                inputs=FaceEmbeddingInput(
                    image=inputs.image,
                    kpps=np.array(det_output.kpss[0]),
                ),
            )  # type: ignore # noqa
        except Exception as e:
            logger.error(f'Failed to process face FaceEmbedding model: {e}')
            raise e  # stop and display full error message

        try:
            embeddings = _convert_str_to_list(emb.embedding)

            query_result = self._vector_db.collection.query(
                query_embeddings=[embeddings],
                n_results=1,
                include=['metadatas', 'distances'],
            )
        except Exception as e:
            logger.error(f'Failed to query ChromaDB: {e}')

        try:
            distances = query_result.get('distances')
            metadatas = query_result.get('metadatas')
            if distances and distances[0]:
                min_distance = distances[0][0]
                similarity = 1 - min_distance
                if similarity > self.settings.embedding_thresh:
                    user_id = str(
                        metadatas[0][0].get(
                            'user_id',
                        ) if metadatas and metadatas[0] else None,
                    )
                    return CheckinOutput(
                        status=True,
                        user_id=user_id,
                    )
        except Exception as e:
            logger.error(
                f'Failed to process similarity: {e}',
            )
        return CheckinOutput(
            status=False,
            user_id='',
        )
