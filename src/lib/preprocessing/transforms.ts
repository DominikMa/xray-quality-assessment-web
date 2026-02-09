/**
 * Image transformation functions using TensorFlow.js
 * Reference: transforms.py:10-75
 */

import * as tf from '@tensorflow/tfjs';

// OpenCV.js will be loaded from CDN and available as global cv
declare const cv: any;

// Normalized target points for ROI extraction
// Points in (x, y) format from -1 to 1
// LeftTop, RightTop, RightBottom, LeftBottom
const NORMALIZED_TARGETS = [
	[-1, -1, 1],
	[1, -1, 1],
	[1, 1, 1],
	[-1, 1, 1]
];

/**
 * Pads tensor dimensions to ensure it has the specified number of dimensions
 * This DOES NOT add feature channels, but ensures the input has [dimensions] number of dimensions
 * E.g. if dimensions = 2 -> [H, W], if dimensions = 4 -> [1, C, H, W]
 *
 * @param tensor - Input tensor
 * @param targetDimensions - Target number of dimensions
 * @returns Tensor with target number of dimensions
 */
export function padDimensionsIfNeeded(tensor: tf.Tensor, targetDimensions: number): tf.Tensor {
	const currentDims = tensor.shape.length;

	if (currentDims === targetDimensions) {
		return tensor;
	}

	if (currentDims > targetDimensions) {
		throw new Error(
			`Cannot reduce dimensions from ${currentDims} to ${targetDimensions}. Use tf.squeeze or tf.reshape instead.`
		);
	}

	// Add dimensions at the beginning (axis 0)
	let result = tensor;
	for (let i = currentDims; i < targetDimensions; i++) {
		result = tf.expandDims(result, 0);
	}

	return result;
}

/**
 * Resizes image so the longest side equals maxSize
 * Maintains aspect ratio
 * Reference: transforms.py:10-18
 *
 * @param image - Input image tensor (2D)
 * @param maxSize - Target size for the longest dimension
 * @returns Resized image tensor
 */
export function longestMaxSize(image: tf.Tensor2D, maxSize: number): tf.Tensor2D {
	return tf.tidy(() => {
		const [h, w] = image.shape;
		const longestSize = Math.max(h, w);
		const factor = maxSize / longestSize;
		const newHeight = Math.round(h * factor);
		const newWidth = Math.round(w * factor);

		// Convert tensor to OpenCV Mat (synchronous)
		const imageData = image.dataSync();
		const imageUint16 = new Uint16Array(imageData);
		const imageMat = new cv.Mat(h, w, cv.CV_16UC1);
		imageMat.data16U.set(imageUint16);
		const resizedImageMat = new cv.Mat();

		cv.resize(
			imageMat,
			resizedImageMat,
			new cv.Size(newWidth, newHeight),
			0, 0,
			cv.INTER_AREA
		);

		const resizedImageData = new Uint16Array(resizedImageMat.data.buffer, resizedImageMat.data.byteOffset, resizedImageMat.rows * resizedImageMat.cols);
		const resizedImage = tf.tensor2d(Array.from(resizedImageData), [newHeight, newWidth]);

		// Cleanup OpenCV Mats
		imageMat.delete();
		resizedImageMat.delete();

		return resizedImage as tf.Tensor2D;
	});
}

/**
 * Pads image to ensure minimum size
 * Centers the image with zero padding
 * Reference: transforms.py:21-31
 *
 * @param image - Input image tensor (2D)
 * @param minSize - Minimum size for both dimensions
 * @returns Padded image tensor
 */
export function padIfNeeded(image: tf.Tensor2D, minSize: number): tf.Tensor2D {
	return tf.tidy(() => {
		const [h, w] = image.shape;
		const newH = Math.max(h, minSize);
		const newW = Math.max(w, minSize);

		// Calculate padding amounts
		const padH = newH - h;
		const padW = newW - w;

		// Calculate offsets for centering
		const offsetH = Math.floor(padH / 2);
		const offsetW = Math.floor(padW / 2);

		// Pad format: [[top, bottom], [left, right]]
		const paddings: [[number, number], [number, number]] = [
			[offsetH, padH - offsetH],
			[offsetW, padW - offsetW]
		];

		// Pad with zeros
		return tf.pad(image, paddings, 0) as tf.Tensor2D;
	});
}


/**
 * Prepares input for standard model inference
 * Reference: transforms.py:41-46
 *
 * @param image - Input image tensor (2D)
 * @param size - Target size (will be square)
 * @param targetDimensions - Target number of dimensions (e.g., 4 for [1, C, H, W])
 * @returns Float32Array ready for ONNX model input
 */
export function prepareInput(
	image: tf.Tensor2D,
	size: number,
	targetDimensions: number
): Float32Array {
	return tf.tidy(() => {
		// 1. Resize maintaining aspect ratio, then pad to square
		const resized = longestMaxSize(image, size);
		const padded = padIfNeeded(resized, size);

		// 2. Normalize: subtract 16384.0 (which is 0.5 * 2^15)
		const normalized = tf.sub(padded, 16384.0);

		// 3. Pad dimensions to target (e.g., [H, W] -> [1, C, H, W])
		const withDimensions = padDimensionsIfNeeded(normalized, targetDimensions);

		// 4. Convert to Float32Array for ONNX input
		return withDimensions.dataSync() as Float32Array;
	});
}

/**
 * Prepares input for ROI model inference with spatial encoding
 * Reference: transforms.py:49-59
 *
 * @param image - Input image tensor (2D)
 * @returns Float32Array with shape [1, 4, 512, 512] ready for ONNX model
 */
export function prepareInputROI(image: tf.Tensor2D): Float32Array {
	return tf.tidy(() => {
		// 1. Apply standard preprocessing (512x512, 2 dimensions for [H, W])
		const SIZE = 512;

		// Resize and pad
		const resized = longestMaxSize(image, SIZE);
		const padded = padIfNeeded(resized, SIZE);

		// Normalize
		const normalized = tf.sub(padded, 16384.0);

		// 2. Generate spatial encoding grid
		const h = SIZE;
		const w = SIZE;

		// Create meshgrid for coordinates
		const y = tf.range(0, h, 1);
		const x = tf.range(0, w, 1);
		const [xGrid, yGrid] = tf.meshgrid(x, y);

		// Normalize coordinates to [-0.5, 0.5]
		const encodingY = tf.sub(tf.div(yGrid, h - 1), 0.5);
		const encodingX = tf.sub(tf.div(xGrid, w - 1), 0.5);

		// 3. Stack encoding channels [2, H, W]
		const encoding = tf.stack([encodingY, encodingX], 0);

		// 4. Add batch dimension to image [1, 1, H, W]
		const imageBatch = tf.expandDims(tf.expandDims(normalized, 0), 0);

		// 5. Add batch dimension to encoding [1, 2, H, W]
		const encodingBatch = tf.expandDims(encoding, 0);

		// 6. Concatenate along channel axis: [1, 1, H, W] + [1, 2, H, W] = [1, 3, H, W]
		const combined = tf.concat([imageBatch, encodingBatch], 1);

		// 7. Convert to Float32Array for ONNX input
		return combined.dataSync() as Float32Array;
	});
}

/**
 * Extracts ROI from image using affine transformation parameters
 * Reference: transforms.py:62-75
 *
 * @param image - Input image tensor (2D)
 * @param theta - Affine transformation parameters (6 values: [a, b, c, d, e, f])
 * @returns ROI tensor (224x224)
 */
export async function getROIForTheta(
	image: tf.Tensor2D,
	theta: Float32Array
): Promise<tf.Tensor2D> {
	// Convert TensorFlow tensor to OpenCV Mat
	const [height, width] = image.shape;

	// 1. Pad to square
	const maxSize = Math.max(height, width);
	const paddedTensor = padIfNeeded(image, maxSize);
	const [h, w] = paddedTensor.shape;

	// Convert padded tensor to OpenCV Mat
	const paddedData = await paddedTensor.data();
	const paddedUint16 = new Uint16Array(paddedData);
	const paddedMat = new cv.Mat(h, w, cv.CV_16UC1);
	paddedMat.data16U.set(paddedUint16);

	// 2. Construct 3x3 transformation matrix
	const fullTheta = [theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], 0, 0, 1];

	// 3. Transform normalized coordinates to pixel coordinates
	const sources: number[][] = [];
	for (let i = 0; i < 4; i++) {
		const target = NORMALIZED_TARGETS[i];
		const x =
			fullTheta[0] * target[0] + fullTheta[1] * target[1] + fullTheta[2] * target[2];
		const y =
			fullTheta[3] * target[0] + fullTheta[4] * target[1] + fullTheta[5] * target[2];

		// Convert from normalized [-1, 1] to pixel coordinates
		const pixelX = ((x + 1) * w) / 2;
		const pixelY = ((y + 1) * h) / 2;
		sources.push([pixelX, pixelY]);
	}

	const targets = [
		[0, 0],
		[224, 0],
		[224, 224]
	];

	// 4. Apply affine transform using OpenCV
	const srcPoints = cv.matFromArray(3, 1, cv.CV_32FC2, [
		sources[0][0],
		sources[0][1],
		sources[1][0],
		sources[1][1],
		sources[2][0],
		sources[2][1]
	]);

	const dstPoints = cv.matFromArray(3, 1, cv.CV_32FC2, [
		targets[0][0],
		targets[0][1],
		targets[1][0],
		targets[1][1],
		targets[2][0],
		targets[2][1]
	]);

	const transform = cv.getAffineTransform(srcPoints, dstPoints);
	const roi = new cv.Mat();
	cv.warpAffine(paddedMat, roi, transform, new cv.Size(224, 224));

	// Convert OpenCV Mat back to TensorFlow tensor
	const roiData = new Uint16Array(roi.data.buffer, roi.data.byteOffset, roi.rows * roi.cols);
	const roiTensor = tf.tensor2d(Array.from(roiData), [224, 224]);

	// Cleanup
	paddedMat.delete();
	srcPoints.delete();
	dstPoints.delete();
	transform.delete();
	roi.delete();
	paddedTensor.dispose();

	return roiTensor;
}
