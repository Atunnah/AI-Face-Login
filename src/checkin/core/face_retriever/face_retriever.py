import psycopg2
import numpy as np
import cv2
from psycopg2 import Error
import face_detector, face_embed, face_landmark
import os

class FaceRetriever:
    def __init__(self, db_name, db_user, db_password, db_host="localhost", db_port="5432"):
        """Initialize database connection parameters and models.

        Args:
            db_name (str): Name of the PostgreSQL database.
            db_user (str): Username for database authentication.
            db_password (str): Password for database authentication.
            db_host (str, optional): Host address of the database. Defaults to "localhost".
            db_port (str, optional): Port number of the database. Defaults to "5432".
        """
        self.db_name = db_name
        self.db_user = db_user
        self.db_password = db_password
        self.db_host = db_host
        self.db_port = db_port
        
        self.face_detector = face_detector
        self.face_embed = face_embed
        self.face_landmark = face_landmark

    def connect_db(self):
        """Establish a connection to the PostgreSQL database.

        Returns:
            psycopg2.connection: A connection object if successful, None if failed.
        
        Raises:
            psycopg2.Error: If the connection to the database fails.
        """
        try:
            return psycopg2.connect(
                dbname=self.db_name,
                user=self.db_user,
                password=self.db_password,
                host=self.db_host,
                port=self.db_port
            )
        except Error as e:
            print(f"Failed to connect to database: {e}")
            return None

    def save_face(self, image_path):
        """Extract face embedding from an image and store it in the database.

        Args:
            image_path (str): Path to the image file to process.
        
        Raises:
            psycopg2.errors.UniqueViolation: If the image_path already exists in the database.
            Exception: If there is an error during image processing or database insertion.
        """
        if not os.path.exists(image_path):
            print(f"Image file not found: {image_path}")
            return
        
        conn = self.connect_db()
        if not conn:
            return
        
        try:
            image = cv2.imread(image_path)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Detect faces
            faces = self.face_detector(image_rgb)
            if not faces:
                print("No face detected in the image!")
                return
            
            # Get landmarks and embedding for the first face
            face = faces[0]  # Assume only one face
            landmarks = self.face_landmark(image_rgb, face)
            face_embedding = self.face_embed.FaceEmbeddingOutput(image_rgb, landmarks)
            face_embedding_bytes = np.array(face_embedding).tobytes()

            # Insert into database
            with conn.cursor() as cur:
                cur.execute("INSERT INTO faces (face_embedding, image_path) VALUES (%s, %s)",
                            (face_embedding_bytes, image_path))
                conn.commit()
                print(f"Successfully saved: {image_path}")
        except psycopg2.errors.UniqueViolation:
            print("This image is already stored in the database!")
        except Exception as e:
            print(f"Error saving face: {e}")
        finally:
            conn.close()
    
    def retrieve_face(self, image_path):
        """Check if a matching face exists in the database using face embedding.

        Args:
            image_path (str): Path to the input image to search for.

        Returns:
            bool: True if a matching face is found, False otherwise.
        
        Raises:
            Exception: If there is an error during image processing or database retrieval.
        """
        if not os.path.exists(image_path):
            print(f"Image file not found: {image_path}")
            return False
        
        conn = self.connect_db()
        if not conn:
            return False
        
        try:
            # Load and process input image
            image = cv2.imread(image_path)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            faces = self.face_detector(image_rgb)
            if not faces:
                print("No face detected in the input image!")
                return False
            
            # Get embedding for the input face
            face = faces[0]  # Assume one face
            landmarks = self.face_landmark(image_rgb, face)
            input_embedding = np.array(self.face_embed.FaceEmbeddingOutput(image_rgb, landmarks))

            # Retrieve stored embeddings from database
            with conn.cursor() as cur:
                cur.execute("SELECT id, face_embedding FROM faces")
                results = cur.fetchall()

                for row in results:
                    person_id, embedding_bytes = row
                    stored_embedding = np.frombuffer(embedding_bytes, dtype=np.float64)

                    # Compute cosine similarity
                    cosine_similarity = np.dot(input_embedding, stored_embedding) / (
                        np.linalg.norm(input_embedding) * np.linalg.norm(stored_embedding)
                    )
                    # Cosine similarity > 0.6 is typically a match
                    if cosine_similarity > 0.6:
                        print(f"Match found! ID: {person_id}, Similarity: {cosine_similarity:.4f}")
                        return True
                print("No match found.")
                return False
        except Exception as e:
            print(f"Error retrieving face: {e}")
            return False
        finally:
            conn.close()
