import face_recognition
import numpy as np

def get_face_encoding(image_path):
    """
    Load an image file and return the face encoding for the first face found in the image.
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        numpy.ndarray: Face encoding or None if no face found
    """
    # Load the image
    image = face_recognition.load_image_file(image_path)
    
    # Find face locations in the image
    face_locations = face_recognition.face_locations(image)
    
    if not face_locations:
        print(f"No face found in {image_path}")
        return None
    
    # Get face encodings for the faces in the image (using the first face found)
    face_encodings = face_recognition.face_encodings(image, face_locations)
    
    if face_encodings:
        return face_encodings[0]
    else:
        print(f"Could not encode face in {image_path}")
        return None

def compute_face_similarity(encoding1, encoding2):
    """
    Compute similarity between two face encodings.
    
    Args:
        encoding1 (numpy.ndarray): First face encoding
        encoding2 (numpy.ndarray): Second face encoding
    
    Returns:
        float: Similarity score (higher means more similar)
    """
    # face_distance returns a numpy array with the distance for each face
    # We convert distance to similarity (1 - distance)
    face_distance = face_recognition.face_distance([encoding1], encoding2)[0]
    
    # Convert distance to similarity (0-1 range where 1 is perfect match)
    similarity = 1 - face_distance
    return similarity

def main():
    # Hardcoded image paths
    image1_path = "image1.png"
    image2_path = "image2.png"
    image3_path = "image3.png"
    
    # Get face encodings for all images
    encoding1 = get_face_encoding(image1_path)
    encoding2 = get_face_encoding(image2_path)
    encoding3 = get_face_encoding(image3_path)
    
    # Check if faces were detected in all images
    if encoding1 is None or encoding2 is None or encoding3 is None:
        print("Could not proceed due to missing face detections.")
        return
    
    # Calculate similarities
    similarity_1_to_2 = compute_face_similarity(encoding1, encoding2)
    similarity_1_to_3 = compute_face_similarity(encoding1, encoding3)
    
    # Print results
    print(f"Similarity between face in image1 and image2: {similarity_1_to_2:.4f}")
    print(f"Similarity between face in image1 and image3: {similarity_1_to_3:.4f}")
    
    # Determine which face is more similar to image1
    if similarity_1_to_2 > similarity_1_to_3:
        print("The face in image1 is MORE similar to the face in image2.")
    elif similarity_1_to_3 > similarity_1_to_2:
        print("The face in image1 is MORE similar to the face in image3.")
    else:
        print("The faces in image2 and image3 are equally similar to the face in image1.")

if __name__ == "__main__":
    main()