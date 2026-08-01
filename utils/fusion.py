import streamlit as st
import numpy as np
from utils.array_tools import float32_to_uint8

def calculate_fusion_weights(illumination_map, enhance, ndim): 
    fusion_weights = np.power(illumination_map, enhance)  
    if ndim==3:                                           
        fusion_weights = np.expand_dims(fusion_weights, axis=2)  
    fusion_weights  = np.where(fusion_weights>1,1,fusion_weights)
    return fusion_weights

    
def fuse_image(image_01, image_exposure_adjusted, fusion_weights):

    # fusion_weights is the weight of the original image; the exposure-adjusted image
    # takes the rest.  Held once, at (h, w, 1), and broadcast over the colour channels.
    weights_complement = 1 - fusion_weights

    # Each of the two products below is a fresh full-resolution array that nothing else
    # references, so float32_to_uint8 may scale it in place.  Out of place it would
    # allocate a second full-resolution array to hold 255 * array before casting.
    exposure_term = image_exposure_adjusted * weights_complement
    enhancement_map = float32_to_uint8(exposure_term, in_place=True)
    del exposure_term, weights_complement

    original_term = image_01 * fusion_weights
    original_map = float32_to_uint8(original_term, in_place=True)
    del original_term

    image_enhanced = enhancement_map + original_map

    return [enhancement_map, image_enhanced]

