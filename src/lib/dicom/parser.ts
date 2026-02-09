/**
 * DICOM file parser using dicom-parser
 */

import * as dicomParser from 'dicom-parser';
import type { ParsedDicom } from '$lib/types/dicom';
import { extractPixelData } from '$lib/dicom/pixel-extractor';

/**
 * Parses a DICOM file and extracts metadata
 * @param file - The DICOM file to parse
 * @returns Promise containing the parsed DICOM dataset
 */
export async function parseDicomFile(file: File): Promise<ParsedDicom> {
	try {
		// Read file as ArrayBuffer
		const arrayBuffer = await file.arrayBuffer();
		const byteArray = new Uint8Array(arrayBuffer);

		// Parse DICOM file
		const dataSet = dicomParser.parseDicom(byteArray);

		// Extract metadata needed for filtering
		const Modality = getString(dataSet, 'x00080060'); // (0008,0060)
		const SOPClassUID = getString(dataSet, 'x00080016'); // (0008,0016)

		// Extract, normalize, and convert pixel data to TensorFlow tensor
		const extractedImage = await extractPixelData(dataSet);

		return {
			isValid: true,
			Modality,
			SOPClassUID,
			image: extractedImage,
		};
	} catch (error) {
		console.error('Error parsing DICOM file:', error);
		return {
			isValid: false,
			validationErrors: [error instanceof Error ? error.message : 'Unknown parsing error']
		};
	}
}

/**
 * Helper function to get a string value from DICOM dataset
 */
function getString(dataSet: dicomParser.DataSet, tag: string): string | undefined {
	try {
		const element = dataSet.elements[tag];
		if (!element) return undefined;
		return dataSet.string(tag);
	} catch {
		return undefined;
	}
}
