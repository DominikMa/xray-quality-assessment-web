/**
 * DICOM metadata types
 */
import * as tf from '@tensorflow/tfjs';

export interface ParsedDicom {
	isValid: boolean;
	validationErrors?: string[];

	// DICOM metadata for filtering
	Modality?: string;
	SOPClassUID?: string;

	// Extracted and normalized image data
	image?: tf.Tensor2D;
}

export interface DicomFilterResult {
	isValid: boolean;
	reason?: string;
}
