/**
 * Model loader with caching for ONNX models
 * Reference: Phase 5 implementation plan
 */

import * as ort from 'onnxruntime-web';

// Configure ONNX Runtime to use CDN for WASM files
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.1/dist/';
import { ClassificationModel, RegressionModel, ROIModel } from './base-model';
import type { BodyPart, View, ClassMap } from '$lib/types/models';
import { asset } from '$app/paths';

/**
 * Model loader singleton with caching
 */
class ModelLoader {
	private cache: Map<string, ort.InferenceSession> = new Map();
	private loading: Map<string, Promise<ort.InferenceSession>> = new Map();

	/**
	 * Loads an ONNX model from the specified path
	 * Uses caching to avoid loading the same model multiple times
	 */
	async load(modelPath: string): Promise<ort.InferenceSession> {
		// Return cached session if available
		if (this.cache.has(modelPath)) {
			return this.cache.get(modelPath)!;
		}

		// Return ongoing load promise if already loading
		if (this.loading.has(modelPath)) {
			return this.loading.get(modelPath)!;
		}

		// Start loading
		const loadPromise = (async () => {
			try {
				const session = await ort.InferenceSession.create(modelPath, {
					executionProviders: ['wasm']
				});

				this.cache.set(modelPath, session);
				this.loading.delete(modelPath);

				return session;
			} catch (error) {
				this.loading.delete(modelPath);
				throw new Error(`Failed to load model from ${modelPath}: ${error}`);
			}
		})();

		this.loading.set(modelPath, loadPromise);
		return loadPromise;
	}

	/**
	 * Clears the model cache
	 */
	clearCache(): void {
		this.cache.clear();
	}

	/**
	 * Gets cache size
	 */
	getCacheSize(): number {
		return this.cache.size;
	}
}

// Export singleton instance
export const modelLoader = new ModelLoader();

/**
 * Model paths configuration
 * Models are served from the static/models directory
 * Uses asset() from SvelteKit to support GitHub Pages subdirectory deployment
 */
export const MODEL_PATHS = {
	bodyPart: asset('/models/body_part.proto'),
	view: (bodyPart: BodyPart) => asset(`/models/view_${bodyPart}.proto`),
	laterality: (bodyPart: BodyPart, view: View) =>
		asset(`/models/laterality_${bodyPart}_${view}.proto`),
	roi: (bodyPart: BodyPart, view: View) => asset(`/models/roi_${bodyPart}_${view}.proto`),
	quality: (bodyPart: BodyPart, view: View) => asset(`/models/quality_${bodyPart}_${view}.proto`)
};

/**
 * Class maps for classification models
 */
export const CLASS_MAPS = {
	bodyPart: {
		0: 'ankle',
		1: 'knee',
		2: 'wrist'
	} as ClassMap,

	view: {
		0: 'ap',
		1: 'lat'
	} as ClassMap,

	laterality: {
		0: 'left',
		1: 'right'
	} as ClassMap
};

/**
 * Loads and creates a body part classification model
 */
export async function loadBodyPartModel(): Promise<ClassificationModel> {
	const session = await modelLoader.load(MODEL_PATHS.bodyPart);
	return new ClassificationModel(session, CLASS_MAPS.bodyPart);
}

/**
 * Loads and creates a view classification model
 */
export async function loadViewModel(bodyPart: BodyPart): Promise<ClassificationModel> {
	const session = await modelLoader.load(MODEL_PATHS.view(bodyPart));
	return new ClassificationModel(session, CLASS_MAPS.view);
}

/**
 * Loads and creates a laterality classification model
 */
export async function loadLateralityModel(
	bodyPart: BodyPart,
	view: View
): Promise<ClassificationModel> {
	const session = await modelLoader.load(MODEL_PATHS.laterality(bodyPart, view));
	return new ClassificationModel(session, CLASS_MAPS.laterality);
}

/**
 * Loads and creates an ROI model
 */
export async function loadROIModel(bodyPart: BodyPart, view: View): Promise<ROIModel> {
	const session = await modelLoader.load(MODEL_PATHS.roi(bodyPart, view));
	return new ROIModel(session);
}

/**
 * Loads and creates a quality regression model
 */
export async function loadQualityModel(
	bodyPart: BodyPart,
	view: View
): Promise<RegressionModel> {
	const session = await modelLoader.load(MODEL_PATHS.quality(bodyPart, view));
	return new RegressionModel(session);
}
