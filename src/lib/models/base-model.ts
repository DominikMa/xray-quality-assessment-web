/**
 * Base model classes for ONNX inference
 * Reference: base.py:104-156
 */

import * as ort from 'onnxruntime-web';
import * as tf from '@tensorflow/tfjs';
import type { ClassMap } from '$lib/types/models';

/**
 * Base model class
 */
export abstract class Model {
	protected session: ort.InferenceSession;
	protected inputName: string;
	protected outputName: string;

	constructor(session: ort.InferenceSession) {
		this.session = session;

		// Get input and output names from the model
		const inputNames = session.inputNames;
		const outputNames = session.outputNames;

		if (inputNames.length === 0) {
			throw new Error('Model has no input');
		}
		if (outputNames.length === 0) {
			throw new Error('Model has no output');
		}

		this.inputName = inputNames[0];
		this.outputName = outputNames[0];
	}

	abstract predict(input: Float32Array, inputShape: number[]): Promise<any>;
}

/**
 * Classification model - outputs class labels
 */
export class ClassificationModel extends Model {
	private classMap: ClassMap;

	constructor(session: ort.InferenceSession, classMap: ClassMap) {
		super(session);
		this.classMap = classMap;
	}

	async predict(
		input: Float32Array,
		inputShape: number[]
	): Promise<{
		className: string;
		classId: number;
		logits: Float32Array;
		probabilities: Float32Array;
		confidence: number;
	}> {
		// Create tensor from input
		const inputTensor = new ort.Tensor('float32', input, inputShape);

		// Run inference
		const feeds: Record<string, ort.Tensor> = {};
		feeds[this.inputName] = inputTensor;

		const results = await this.session.run(feeds);
		const output = results[this.outputName];

		// Get logits
		const logits = output.data as Float32Array;

		// Apply softmax to get probabilities and find predicted class using TensorFlow.js
		const { probabilities, classId } = tf.tidy(() => {
			const logitsTensor = tf.tensor1d(Array.from(logits));
			const probsTensor = tf.softmax(logitsTensor);
			const classIdTensor = tf.argMax(probsTensor);

			return {
				probabilities: probsTensor.dataSync() as Float32Array,
				classId: classIdTensor.dataSync()[0]
			};
		});

		const className = this.classMap[classId];
		const confidence = probabilities[classId];

		return {
			className,
			classId,
			logits,
			probabilities,
			confidence
		};
	}
}

/**
 * Regression model - outputs continuous values
 */
export class RegressionModel extends Model {
	async predict(input: Float32Array, inputShape: number[]): Promise<number> {
		// Create tensor from input
		const inputTensor = new ort.Tensor('float32', input, inputShape);

		// Run inference
		const feeds: Record<string, ort.Tensor> = {};
		feeds[this.inputName] = inputTensor;

		const results = await this.session.run(feeds);
		const output = results[this.outputName];

		// Return first value (quality score)
		return (output.data as Float32Array)[0];
	}
}

/**
 * ROI model - outputs affine transformation parameters
 */
export class ROIModel extends Model {
	async predict(input: Float32Array, inputShape: number[]): Promise<Float32Array> {
		// Create tensor from input
		const inputTensor = new ort.Tensor('float32', input, inputShape);

		// Run inference
		const feeds: Record<string, ort.Tensor> = {};
		feeds[this.inputName] = inputTensor;

		const results = await this.session.run(feeds);
		const output = results[this.outputName];

		// Return theta parameters (6 values for affine transform)
		return output.data as Float32Array;
	}
}
