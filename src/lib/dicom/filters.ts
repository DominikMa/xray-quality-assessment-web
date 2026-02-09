/**
 * DICOM filtering based on DICOM standard
 * Reference: dicom_server.py:145-155
 */

import type { ParsedDicom, DicomFilterResult } from '$lib/types/dicom';

/**
 * Supported DICOM modalities for X-ray imaging
 * DX = Digital Radiography
 * CR = Computed Radiography
 */
const SUPPORTED_MODALITIES = new Set(['DX', 'CR']);

/**
 * Supported SOP Class UIDs
 * 1.2.840.10008.5.1.4.1.1.1 - Computed Radiography Image Storage
 * 1.2.840.10008.5.1.4.1.1.1.1 - Digital X-Ray Image Storage - For Presentation
 * 1.2.840.10008.5.1.4.1.1.1.1.1 - Digital X-Ray Image Storage - For Processing
 */
const SUPPORTED_SOP_CLASS_UIDS = new Set([
	'1.2.840.10008.5.1.4.1.1.1',
	'1.2.840.10008.5.1.4.1.1.1.1',
	'1.2.840.10008.5.1.4.1.1.1.1.1'
]);

/**
 * Validates a parsed DICOM against supported modalities and SOP Class UIDs
 * @param parsedDicom - The parsed DICOM to validate
 * @returns Validation result with isValid flag and optional reason for rejection
 */
export function validateDicomDataset(parsedDicom: ParsedDicom): DicomFilterResult {
	// Check Modality
	if (!parsedDicom.Modality) {
		return {
			isValid: false,
			reason: 'Missing Modality tag'
		};
	}

	if (!SUPPORTED_MODALITIES.has(parsedDicom.Modality)) {
		return {
			isValid: false,
			reason: `Unsupported Modality: ${parsedDicom.Modality}. Expected DX or CR.`
		};
	}

	// Check SOPClassUID
	if (!parsedDicom.SOPClassUID) {
		return {
			isValid: false,
			reason: 'Missing SOPClassUID tag'
		};
	}

	if (!SUPPORTED_SOP_CLASS_UIDS.has(parsedDicom.SOPClassUID)) {
		return {
			isValid: false,
			reason: `Unsupported SOPClassUID: ${parsedDicom.SOPClassUID}. Expected CR or DX image storage.`
		};
	}

	return {
		isValid: true
	};
}
