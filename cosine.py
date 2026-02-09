import math 

def cosine_similarity(vec1,vec2):
    dot_product = sum(x*y for x,y in zip(vec1,vec2))
    magnitude_vec1 = math.sqrt(sum(x**2 for x in vec1))
    magnitude_vec2 = math.sqrt(sum(y**2 for y in vec2))
    return dot_product / (magnitude_vec1 * magnitude_vec2)

