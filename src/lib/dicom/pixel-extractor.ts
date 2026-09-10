/**
 * DICOM pixel data extraction and photometric interpretation handling
 * Reference: utils.py:47-69, 93-101
 */

import * as dicomParser from 'dicom-parser';
import * as tf from '@tensorflow/tfjs';

/**
 * Extracts pixel data from a parsed DICOM dataset
 * @param dataSet - Pre-parsed DICOM dataset from dicomParser
 * @returns Extracted pixel data as Uint16Array with metadata
 */
export async function extractPixelData(dataSet: dicomParser.DataSet): Promise<tf.Tensor2D> {
	// Get image dimensions directly from DICOM tags using correct data types
	const width = getUint16(dataSet, 'x00280011'); // (0028,0011) Columns - VR: US
	const height = getUint16(dataSet, 'x00280010'); // (0028,0010) Rows - VR: US
	const bitsStored = getUint16(dataSet, 'x00280101'); // (0028,0101) BitsStored - VR: US
	const bitsAllocated = getUint16(dataSet, 'x00280100'); // (0028,0100) BitsAllocated - VR: US
	const photometricInterpretation = getString(dataSet, 'x00280004'); // (0028,0004) PhotometricInterpretation - VR: CS

	if (!width || !height || !bitsStored || !bitsAllocated || !photometricInterpretation) {
		throw new Error('Missing required DICOM tags for pixel data extraction');
	}

	// Get pixel data element
	const pixelDataElement = dataSet.elements.x7fe00010;
	if (!pixelDataElement) {
		throw new Error('Pixel data not found in DICOM file');
	}

	// Encapsulated Pixel Data contains compressed frame bytes, not native samples.
	// Decode it before constructing the image tensor.
	let pixelData: Uint8Array | Int8Array | Uint16Array | Int16Array;
	if (pixelDataElement.encapsulatedPixelData) {
		pixelData = await decodeCompressedPixelData(
			dataSet,
			pixelDataElement,
			height,
			width,
			bitsAllocated
		);
	} else if (bitsAllocated === 16) {
		// Create Uint16Array view of the pixel data
		const pixelDataOffset = pixelDataElement.dataOffset;
		const pixelDataLength = pixelDataElement.length;
		pixelData = new Uint16Array(
			dataSet.byteArray.buffer,
			pixelDataOffset,
			pixelDataLength / 2 // length is in bytes, Uint16Array needs count
		);
		// Create a copy to avoid issues with the underlying buffer
		pixelData = new Uint16Array(pixelData);
	} else if (bitsAllocated === 8) {
		// Convert 8-bit to 16-bit
		const pixelDataOffset = pixelDataElement.dataOffset;
		const pixelDataLength = pixelDataElement.length;
		const pixelData8 = new Uint8Array(dataSet.byteArray.buffer, pixelDataOffset, pixelDataLength);
		pixelData = new Uint16Array(pixelData8.length);
		for (let i = 0; i < pixelData8.length; i++) {
			pixelData[i] = pixelData8[i];
		}
	} else {
		throw new Error(`Unsupported bits allocated: ${bitsAllocated}`);
	}

	// Create TensorFlow 2D array from pixel data
	let imageTensor = tf.tensor2d(Array.from(pixelData), [height, width], 'int32');

	// Handle photometric interpretation
	imageTensor = handlePhotometricInterpretation(imageTensor, photometricInterpretation);

	// Normalize to 15-bit depth
	imageTensor = normalizeTo15Bit(imageTensor, bitsStored);

	// Return the normalized 2D tensor
	return imageTensor;
}

/**
 * Decodes the first (and, for this application, only) encapsulated image frame.
 */
async function decodeCompressedPixelData(
	dataSet: dicomParser.DataSet,
	pixelDataElement: dicomParser.Element,
	height: number,
	width: number,
	bitsAllocated: number
): Promise<Uint8Array | Int8Array | Uint16Array | Int16Array> {
	// Codecs include several WASM decoders, so only load them when an
	// encapsulated image actually needs decompression.
	const { default: dicomCodec } = await import('@cornerstonejs/dicom-codec');
	const transferSyntaxUID = getString(dataSet, 'x00020010'); // (0002,0010) Transfer Syntax UID
	if (!transferSyntaxUID) {
		throw new Error('Missing Transfer Syntax UID for compressed DICOM pixel data');
	}
	if (!dicomCodec.hasCodec(transferSyntaxUID)) {
		throw new Error(`Unsupported compressed DICOM transfer syntax: ${transferSyntaxUID}`);
	}

	const numberOfFrames = Number.parseInt(getString(dataSet, 'x00280008') ?? '1', 10);
	if (!Number.isFinite(numberOfFrames) || numberOfFrames !== 1) {
		throw new Error('Multi-frame compressed DICOM images are not supported');
	}

	const fragments = pixelDataElement.fragments;
	if (!fragments?.length) {
		throw new Error('Compressed DICOM pixel data contains no fragments');
	}

	const compressedFrame = pixelDataElement.basicOffsetTable?.length
		? dicomParser.readEncapsulatedImageFrame(dataSet, pixelDataElement, 0)
		: dicomParser.readEncapsulatedPixelDataFromFragments(
				dataSet,
				pixelDataElement,
				0,
				fragments.length
			);

	const pixelRepresentation = getUint16(dataSet, 'x00280103') ?? 0;
	const samplesPerPixel = getUint16(dataSet, 'x00280002') ?? 1;
	const decoded = await dicomCodec.decode(
		compressedFrame,
		{
			rows: height,
			columns: width,
			bitsAllocated,
			samplesPerPixel,
			signed: pixelRepresentation === 1,
			pixelRepresentation
		},
		transferSyntaxUID
	);
	const pixelData = dicomCodec.getPixelData(
		decoded.imageFrame,
		decoded.imageInfo,
		transferSyntaxUID
	);

	if (pixelData.length !== height * width * samplesPerPixel) {
		throw new Error(
			`Decoded pixel data size does not match image dimensions: expected ${height * width * samplesPerPixel}, got ${pixelData.length}`
		);
	}

	if (getString(dataSet, 'x00282110') === '01') {
		const accessionNumber = getString(dataSet, 'x00080050') ?? '<unknown>';
		console.warn(`DICOM file ${accessionNumber} has been lossy compressed`);
	}

	return pixelData;
}

/**
 * Handles photometric interpretation conversion using TensorFlow.js
 * MONOCHROME2: Use as-is (0 = black, max = white)
 * MONOCHROME1: Invert (0 = white, max = black) -> need to convert to MONOCHROME2
 * Reference: utils.py:47-69
 */
function handlePhotometricInterpretation(
	imageTensor: tf.Tensor2D,
	photometricInterpretation: string
): tf.Tensor2D {
	if (photometricInterpretation === 'MONOCHROME2') {
		return imageTensor;
	}

	if (photometricInterpretation === 'MONOCHROME1') {
		// MONOCHROME1 means: minimum sample value = white, maximum = black
		// Need to invert to MONOCHROME2 (minimum = black, maximum = white)

		return tf.tidy(() => {
			// Find maximum value
			const maximum = tf.max(imageTensor).dataSync()[0];

			// Remove background: replace maximum with second-largest
			// Create a mask for pixels equal to maximum
			const mask = tf.equal(imageTensor, maximum);

			// Find unique values and get second largest
			const flatData = imageTensor.dataSync();
			const uniqueValues = Array.from(new Set(flatData)).sort((a, b) => b - a);
			const secondLargest = uniqueValues.length > 1 ? uniqueValues[1] : maximum;

			// Replace maximum with second largest
			let processed = tf.where(
				mask,
				tf.fill(imageTensor.shape, secondLargest, 'int32'),
				imageTensor
			);

			// Find new maximum after replacement
			const newMaximum = tf.max(processed).dataSync()[0];

			// Invert: pixel = max - pixel
			processed = tf.sub(newMaximum, processed);

			return processed as tf.Tensor2D;
		});
	}

	throw new Error(`Unsupported photometric interpretation: ${photometricInterpretation}`);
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

/**
 * Helper function to get a uint16 value from DICOM dataset
 */
function getUint16(dataSet: dicomParser.DataSet, tag: string): number | undefined {
	try {
		const element = dataSet.elements[tag];
		if (!element) return undefined;
		return dataSet.uint16(tag);
	} catch {
		return undefined;
	}
}

/**
 * Normalizes pixel data to 15-bit depth using TensorFlow.js
 * If BitsStored > 15: divide by 2^(BitsStored - 15)
 * If BitsStored < 15: multiply by 2^(15 - BitsStored)
 * If BitsStored = 15: return as-is
 *
 * @param imageTensor - Input image tensor (2D)
 * @param bitsStored - Number of bits stored in the DICOM file
 * @returns Normalized image tensor with effective 15-bit depth
 */
export function normalizeTo15Bit(imageTensor: tf.Tensor2D, bitsStored: number): tf.Tensor2D {
	return tf.tidy(() => {
		// Always convert to float32 for consistency
		let tensor = tf.cast(imageTensor, 'float32');

		// Normalize based on bits stored
		if (bitsStored > 15) {
			// Divide by 2^(bitsStored - 15) to reduce to 15-bit range
			const divisor = Math.pow(2, bitsStored - 15);
			tensor = tf.div(tensor, divisor);
		} else if (bitsStored < 15) {
			// Multiply by 2^(15 - bitsStored) to scale up to 15-bit range
			const multiplier = Math.pow(2, 15 - bitsStored);
			tensor = tf.mul(tensor, multiplier);
		}
		// If bitsStored === 15, just return as float32 without scaling

		return tensor as tf.Tensor2D;
	});
}
