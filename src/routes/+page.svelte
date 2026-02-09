<script lang="ts">
	import { parseDicomFile } from '$lib/dicom/parser';
	import { validateDicomDataset } from '$lib/dicom/filters';
	import {
		loadBodyPartModel,
		loadViewModel,
		loadLateralityModel,
		loadROIModel,
		loadQualityModel
	} from '$lib/models/model-loader';
	import { prepareInput, prepareInputROI, getROIForTheta } from '$lib/preprocessing/transforms';
	import type { ParsedDicom } from '$lib/types/dicom';
	import type { BodyPart, View, Laterality } from '$lib/types/models';
	import * as tf from '@tensorflow/tfjs';

	// State for file handling
	let selectedFile: File | null = $state(null);
	let parsedDicom: ParsedDicom | null = $state(null);
	let isProcessing = $state(false);
	let imageDataUrl: string | null = $state(null);

	// State for prediction results
	let isPredicting = $state(false);
	let roiImageUrl: string | null = $state(null);

	// Step-by-step progress tracking
	interface PredictionStep {
		name: string;
		status: 'pending' | 'in_progress' | 'complete';
		data?: string;
	}

	let predictionSteps: PredictionStep[] = $state([]);

	// Model preloading state
	let modelsLoaded = $state(false);
	let isLoadingModels = $state(false);
	let modelLoadProgress = $state(0);
	let totalModels = $state(0);
	let loadedModels = $state(0);

	// Approximate model sizes (in MB) - EfficientNet models are typically 15-20MB each
	const APPROXIMATE_TOTAL_SIZE_MB = 250; // 22 models × ~16MB average

	/**
	 * Preload all models
	 */
	async function handlePreloadModels() {
		if (modelsLoaded || isLoadingModels) return;

		isLoadingModels = true;
		loadedModels = 0;

		const bodyParts: BodyPart[] = ['ankle', 'knee', 'wrist'];
		const views: View[] = ['ap', 'lat'];

		// Calculate total number of models
		totalModels =
			1 + // body part model
			bodyParts.length + // view models (3)
			bodyParts.length * views.length + // laterality models (6)
			bodyParts.length * views.length + // ROI models (6)
			bodyParts.length * views.length; // quality models (6)
		// Total: 22 models

		try {
			// 1. Load body part model
			await loadBodyPartModel();
			loadedModels++;
			modelLoadProgress = Math.round((loadedModels / totalModels) * 100);

			// 2. Load view models for each body part
			for (const bodyPart of bodyParts) {
				await loadViewModel(bodyPart);
				loadedModels++;
				modelLoadProgress = Math.round((loadedModels / totalModels) * 100);
			}

			// 3. Load laterality, ROI, and quality models for each combination
			for (const bodyPart of bodyParts) {
				for (const view of views) {
					// Laterality model
					await loadLateralityModel(bodyPart, view);
					loadedModels++;
					modelLoadProgress = Math.round((loadedModels / totalModels) * 100);

					// ROI model
					await loadROIModel(bodyPart, view);
					loadedModels++;
					modelLoadProgress = Math.round((loadedModels / totalModels) * 100);

					// Quality model
					await loadQualityModel(bodyPart, view);
					loadedModels++;
					modelLoadProgress = Math.round((loadedModels / totalModels) * 100);
				}
			}

			modelsLoaded = true;
			console.log('All models loaded successfully!');
		} catch (error) {
			console.error('Error loading models:', error);
			alert(`Failed to load models: ${error instanceof Error ? error.message : 'Unknown error'}`);
		} finally {
			isLoadingModels = false;
		}
	}

	async function handleFileSelect(event: Event) {
		const input = event.target as HTMLInputElement;
		if (!input.files || input.files.length === 0) return;

		selectedFile = input.files[0];
		isProcessing = true;
		imageDataUrl = null;
		predictionSteps = [];
		roiImageUrl = null;

		try {
			// Parse DICOM file (includes pixel extraction and normalization)
			parsedDicom = await parseDicomFile(selectedFile);

			// Generate image display if parsing succeeded
			if (parsedDicom.isValid && parsedDicom.image) {
				generateImageDisplay(parsedDicom.image);
			}
		} catch (error) {
			console.error('Error processing DICOM file:', error);
		} finally {
			isProcessing = false;
		}
	}

	function generateImageDisplay(image: tf.Tensor2D) {
		const width = image.shape[1];
		const height = image.shape[0];
		const canvas = document.createElement('canvas');
		canvas.width = width;
		canvas.height = height;
		const ctx = canvas.getContext('2d');

		if (!ctx) return;

		// Convert tensor to 8-bit RGBA using TensorFlow.js
		const rgbaTensor = tf.tidy(() => {
			const maxValue = tf.max(image);
			const normalized = tf.div(tf.mul(image, 255), maxValue);
			const alpha = tf.add(tf.zerosLike(image), 255);
			const rgba = tf.stack([normalized, normalized, normalized, alpha], 2);
			return tf.reshape(rgba, [-1]);
		});

		const rgbaData = new Uint8ClampedArray(rgbaTensor.dataSync());
		rgbaTensor.dispose();

		const imageData = new ImageData(rgbaData, width, height);
		ctx.putImageData(imageData, 0, 0);
		imageDataUrl = canvas.toDataURL('image/png');
	}

	async function handlePredict() {
		if (!parsedDicom || !parsedDicom.image) return;

		isPredicting = true;
		roiImageUrl = null;

		// Initialize prediction steps (without preprocessing)
		predictionSteps = [
			{ name: 'Body Part Recognition', status: 'pending' },
			{ name: 'View Recognition', status: 'pending' },
			{ name: 'Laterality Recognition', status: 'pending' },
			{ name: 'ROI Extraction', status: 'pending' },
			{ name: 'Quality Assessment', status: 'pending' }
		];

		try {
			// Preprocessing (not shown as a separate step)
			const preparedInput = await prepareInput(parsedDicom.image, 224, 4);

			// Step 1: Body Part Recognition
			predictionSteps[0].status = 'in_progress';
			const bodyPartModel = await loadBodyPartModel();
			const bodyPartResult = await bodyPartModel.predict(preparedInput, [1, 1, 224, 224]);
			const bodyPart = bodyPartResult.className as BodyPart;
			const bodyPartConfidence = bodyPartResult.confidence;
			predictionSteps[0].status = 'complete';
			predictionSteps[0].data = `Detected Body Part: ${bodyPart.charAt(0).toUpperCase() + bodyPart.slice(1)}\nConfidence: ${(bodyPartConfidence * 100).toFixed(2)}%`;

			// Step 2: View Recognition
			predictionSteps[1].status = 'in_progress';
			const viewModel = await loadViewModel(bodyPart);
			const viewResult = await viewModel.predict(preparedInput, [1, 1, 224, 224]);
			const view = viewResult.className as View;
			const viewConfidence = viewResult.confidence;
			predictionSteps[1].status = 'complete';
			predictionSteps[1].data = `Detected View: ${view.toUpperCase()}\nConfidence: ${(viewConfidence * 100).toFixed(2)}%`;

			// Step 3: Laterality Recognition
			predictionSteps[2].status = 'in_progress';
			const lateralityModel = await loadLateralityModel(bodyPart, view);
			const lateralityResult = await lateralityModel.predict(preparedInput, [1, 1, 224, 224]);
			const laterality = lateralityResult.className as Laterality;
			const lateralityConfidence = lateralityResult.confidence;
			predictionSteps[2].status = 'complete';
			predictionSteps[2].data = `Detected Laterality: ${laterality.charAt(0).toUpperCase() + laterality.slice(1)}\nConfidence: ${(lateralityConfidence * 100).toFixed(2)}%`;

			// Step 4: ROI Extraction
			predictionSteps[3].status = 'in_progress';
			const roiInput = await prepareInputROI(parsedDicom.image);
			const roiModel = await loadROIModel(bodyPart, view);
			const theta = await roiModel.predict(roiInput, [1, 3, 512, 512]);
			const roiImage = await getROIForTheta(parsedDicom.image, theta);
			predictionSteps[3].status = 'complete';

			// Generate ROI image display
			const roiCanvas = document.createElement('canvas');
			roiCanvas.width = 224;
			roiCanvas.height = 224;
			const ctx = roiCanvas.getContext('2d');

			if (ctx) {
				const rgbaTensor = tf.tidy(() => {
					const maxValue = tf.max(roiImage);
					const normalized = tf.div(tf.mul(roiImage, 255), maxValue);
					const alpha = tf.fill([224, 224], 255);
					const rgba = tf.stack([normalized, normalized, normalized, alpha], 2);
					return tf.reshape(rgba, [-1]).toInt();
				});

				const rgbaData = new Uint8ClampedArray(rgbaTensor.dataSync());
				rgbaTensor.dispose();

				const imageData = new ImageData(rgbaData, 224, 224);
				ctx.putImageData(imageData, 0, 0);
				roiImageUrl = roiCanvas.toDataURL('image/png');
			}

			predictionSteps[3].data = 'Region of Interest extracted';

			// Step 5: Quality Assessment
			predictionSteps[4].status = 'in_progress';
			const roiPrepared = await prepareInput(roiImage, 224, 4);
			const qualityModel = await loadQualityModel(bodyPart, view);
			const qualityScore = await qualityModel.predict(roiPrepared, [1, 1, 224, 224]);
			predictionSteps[4].status = 'complete';
			predictionSteps[4].data = `Quality Score: ${qualityScore.toFixed(2)}`;
		} catch (error) {
			console.error('Prediction error:', error);
			alert(`Prediction failed: ${error instanceof Error ? error.message : 'Unknown error'}`);
		} finally {
			isPredicting = false;
		}
	}

	// Compute validation result
	const validationResult = $derived.by(() => {
		if (parsedDicom && parsedDicom.isValid) {
			return validateDicomDataset(parsedDicom);
		}
		return null;
	});
</script>

<div class="mx-auto max-w-7xl p-8">
	<h1 class="mb-8 text-3xl font-bold">X-Ray Quality Analyzer</h1>

	<!-- Model Loading Section (Always Visible) -->
	<div class="mb-8 space-y-4">
		{#if !modelsLoaded && !isLoadingModels}
			<!-- Preload Models Button -->
			<div class="rounded-lg border border-blue-200 bg-blue-50 p-6">
				<div class="mb-3 text-center">
					<p class="mb-2 text-sm text-gray-700">
						Models need to be loaded before selecting a file. This will download approximately
						<span class="font-semibold">{APPROXIMATE_TOTAL_SIZE_MB} MB</span> of data.
					</p>
					<p class="text-xs text-gray-600">
						(22 models including body part, view, laterality, ROI, and quality models)
					</p>
				</div>
				<div class="flex justify-center">
					<button
						onclick={handlePreloadModels}
						class="rounded-lg bg-blue-600 px-8 py-3 font-semibold text-white transition hover:bg-blue-700"
					>
						Load Models (~{APPROXIMATE_TOTAL_SIZE_MB} MB)
					</button>
				</div>
			</div>
		{/if}

		{#if isLoadingModels}
			<!-- Loading Progress -->
			<div class="rounded-lg border border-blue-200 bg-blue-50 p-6">
				<div class="mb-3 text-center">
					<p class="mb-2 font-semibold text-gray-700">Loading Models...</p>
					<p class="text-sm text-gray-600">
						{loadedModels} / {totalModels} models loaded ({modelLoadProgress}%)
					</p>
				</div>
				<div class="mx-auto w-full max-w-md">
					<div class="h-3 overflow-hidden rounded-full bg-gray-200">
						<div
							class="h-full bg-blue-600 transition-all duration-300"
							style="width: {modelLoadProgress}%"
						></div>
					</div>
				</div>
			</div>
		{/if}

		{#if modelsLoaded}
			<!-- Models Loaded Success Message -->
			<div class="rounded-lg border border-green-200 bg-green-50 p-4 text-center">
				<p class="text-sm text-green-700">
					✓ All models loaded successfully! You can now select a DICOM file.
				</p>
			</div>
		{/if}
	</div>

	<!-- File Selection and Data Privacy (Two columns on desktop, stacked on mobile, only show when models are loaded) -->
	{#if modelsLoaded}
		<div class="mb-8 grid grid-cols-1 gap-6 md:grid-cols-2">
			<!-- Left Column: File Selection -->
			<div class="flex flex-col">
				<h2 class="mb-4 text-xl font-semibold">Select a file</h2>
				<div class="flex flex-1 items-center justify-center rounded-lg border-2 border-dashed border-gray-300 bg-gray-50 p-8">
					<label for="file-upload" class="w-full cursor-pointer">
						<div class="text-center">
							<svg
								class="mx-auto mb-4 size-12 text-gray-400"
								fill="none"
								stroke="currentColor"
								viewBox="0 0 24 24"
							>
								<path
									stroke-linecap="round"
									stroke-linejoin="round"
									stroke-width="2"
									d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"
								></path>
							</svg>
							<p class="mb-2 text-sm text-gray-700">
								<span class="font-semibold">Click to select a file</span> or drag and drop
							</p>
							<p class="text-xs text-gray-500">DICOM files (.dcm)</p>
						</div>
						<input
							id="file-upload"
							type="file"
							accept=".dcm,.dicom"
							class="hidden"
							onchange={handleFileSelect}
						/>
					</label>
				</div>
			</div>

			<!-- Right Column: Data Privacy Information -->
			<div class="flex flex-col">
				<h2 class="mb-4 text-xl font-semibold">Is my data safe?</h2>
				<div class="flex flex-1 flex-col rounded-lg border border-gray-300 bg-gray-50 p-6">
					<p class="mb-3 text-sm text-gray-700">
						<strong>Yes! Your data never leaves your browser.</strong> All analysis happens
						locally on your device using machine learning models running in your browser.
					</p>
					<p class="mb-3 text-sm text-gray-600">If you don't believe this, you can verify by:</p>
					<ul class="mb-3 list-inside list-disc space-y-1 text-sm text-gray-600">
						<li>Turn off your internet connection after models are loaded - the app will still work</li>
						<li>
							View the source code on <a
								href="https://github.com/DominikMa/xray-quality-assessment-web"
								target="_blank"
								class="text-blue-600 underline hover:text-blue-800"
								>GitHub</a
							>
						</li>
						<li>
							Use the Python application
							<a
								href="https://github.com/DominikMa/xray-quality-assessment"
								target="_blank"
								class="text-blue-600 underline hover:text-blue-800"
								>Python application</a
							>
							instead
						</li>
					</ul>
					<p class="text-xs text-gray-500">
						No data is uploaded to any server.<br>All processing is done client-side.
					</p>
				</div>
			</div>
		</div>
	{/if}

	{#if isProcessing}
		<div class="mb-4 text-center">
			<p class="text-gray-600">Processing DICOM file...</p>
		</div>
	{/if}

	{#if parsedDicom}
		<div class="space-y-4">
			<!-- Parse Errors (show if parsing failed) -->
			{#if !parsedDicom.isValid && parsedDicom.validationErrors}
				<div class="rounded-lg bg-red-50 p-6 shadow">
					<h2 class="mb-4 text-xl font-semibold text-red-800">Parse Errors</h2>
					<ul class="list-inside list-disc space-y-1 text-sm text-red-700">
						{#each parsedDicom.validationErrors as error}
							<li>{error}</li>
						{/each}
					</ul>
				</div>
			{/if}

			<!-- Combined File Information and Image Display (two columns on desktop, stacked on mobile) -->
			{#if parsedDicom.isValid && parsedDicom.image && imageDataUrl}
				<div class="grid grid-cols-1 gap-4 md:grid-cols-2">
					<!-- Left Column: Combined File Information -->
					<div class="rounded-lg bg-white p-6 shadow">
						<h2 class="mb-4 text-xl font-semibold">File Information</h2>

						<div class="space-y-2 text-sm">
							<div class="grid grid-cols-[120px_1fr] gap-2">
								<span class="font-medium">Filename:</span>
								<span class="break-all">{selectedFile?.name || 'Unknown'}</span>
							</div>
							<div class="grid grid-cols-[120px_1fr] gap-2">
								<span class="font-medium">Size:</span>
								<span>{selectedFile ? (selectedFile.size / 1024).toFixed(2) : '0'} KB</span>
							</div>
							<div class="grid grid-cols-[120px_1fr] gap-2">
								<span class="font-medium">Parse Status:</span>
								<span class="text-green-600">✓ Parsed successfully</span>
							</div>
							{#if validationResult}
								<div class="grid grid-cols-[120px_1fr] gap-2">
									<span class="font-medium">Validation Status:</span>
									<span class={validationResult.isValid ? 'text-green-600' : 'text-red-600'}>
										{validationResult.isValid ? '✓ Valid DICOM file' : '✗ Invalid DICOM file'}
										{#if !validationResult.isValid && validationResult.reason}
											<span class="block text-red-600">{validationResult.reason}</span>
										{/if}
									</span>
								</div>
							{/if}
							<div class="grid grid-cols-[120px_1fr] gap-2">
								<span class="font-medium">Modality:</span>
								<span>{parsedDicom.Modality || 'Not specified'}</span>
							</div>
							<div class="grid grid-cols-[120px_1fr] gap-2">
								<span class="font-medium">SOP Class UID:</span>
								<span class="break-all font-mono text-xs">{parsedDicom.SOPClassUID || 'Not specified'}</span>
							</div>
							<div class="grid grid-cols-[120px_1fr] gap-2">
								<span class="font-medium">Image Size:</span>
								<span>{parsedDicom.image.shape[1]} × {parsedDicom.image.shape[0]}</span>
							</div>
						</div>
					</div>

					<!-- Right Column: Extracted Image -->
					<div class="rounded-lg bg-white p-6 shadow">
						<h2 class="mb-4 text-xl font-semibold">Extracted Image</h2>
						<div class="flex justify-center">
							<img
								src={imageDataUrl}
								alt="Extracted DICOM"
								class="max-h-[500px] rounded border border-gray-300"
							/>
						</div>
					</div>
				</div>

				<!-- Prediction Button -->
				<div class="flex justify-center">
					<button
						onclick={handlePredict}
						disabled={isPredicting}
						class="rounded-lg bg-blue-600 px-8 py-3 font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-gray-400"
					>
						{isPredicting ? 'Running Prediction...' : 'Run Quality Analysis'}
					</button>
				</div>
			{/if}
		</div>
	{/if}

	<!-- Step-by-step progress visualization -->
	{#if predictionSteps.length > 0}
		<div class="mt-8">
			<h2 class="mb-4 text-2xl font-semibold">Analysis Results</h2>

			<!-- Two-column layout: Recognition steps (left) and ROI (right), stacked on mobile -->
			<div class="mb-4 grid grid-cols-1 gap-4 md:grid-cols-2">
				<!-- Left column: First 3 recognition steps -->
				<div class="space-y-4">
					{#each predictionSteps.slice(0, 3) as step}
						<div
							class="rounded-lg border p-6 shadow transition-all {step.status === 'complete'
								? 'border-green-300 bg-white'
								: step.status === 'in_progress'
									? 'border-blue-300 bg-blue-50'
									: 'border-gray-200 bg-gray-50'}"
						>
							<div class="flex items-start gap-4">
								<div class="flex size-8 items-center justify-center">
									{#if step.status === 'complete'}
										<svg
											class="size-6 text-green-600"
											fill="none"
											stroke="currentColor"
											viewBox="0 0 24 24"
										>
											<path
												stroke-linecap="round"
												stroke-linejoin="round"
												stroke-width="2"
												d="M5 13l4 4L19 7"
											></path>
										</svg>
									{:else if step.status === 'in_progress'}
										<div
											class="size-5 animate-spin rounded-full border-2 border-blue-600 border-t-transparent"
										></div>
									{:else}
										<div class="size-6 rounded-full border-2 border-gray-300"></div>
									{/if}
								</div>
								<div class="flex-1">
									<h3 class="mb-2 text-xl font-semibold">{step.name}</h3>
									{#if step.data}
										<div class="space-y-1 text-sm">
											{#each step.data.split('\n') as line}
												{#if line.includes(':')}
													<div class="grid grid-cols-2 gap-4">
														<span class="font-medium">{line.split(':')[0]}:</span>
														<span class="capitalize text-blue-600"
															>{line.split(':')[1].trim()}</span
														>
													</div>
												{:else}
													<p class="text-gray-600">{line}</p>
												{/if}
											{/each}
										</div>
									{/if}
								</div>
							</div>
						</div>
					{/each}
				</div>

				<!-- Right column: ROI Extraction (index 3) -->
				{#if predictionSteps.length > 3}
					{@const roiStep = predictionSteps[3]}
					<div
						class="rounded-lg border p-6 shadow transition-all {roiStep.status === 'complete'
							? 'border-green-300 bg-white'
							: roiStep.status === 'in_progress'
								? 'border-blue-300 bg-blue-50'
								: 'border-gray-200 bg-gray-50'}"
					>
						<div class="flex items-start gap-4">
							<div class="flex size-8 items-center justify-center">
								{#if roiStep.status === 'complete'}
									<svg
										class="size-6 text-green-600"
										fill="none"
										stroke="currentColor"
										viewBox="0 0 24 24"
									>
										<path
											stroke-linecap="round"
											stroke-linejoin="round"
											stroke-width="2"
											d="M5 13l4 4L19 7"
										></path>
									</svg>
								{:else if roiStep.status === 'in_progress'}
									<div
										class="size-5 animate-spin rounded-full border-2 border-blue-600 border-t-transparent"
									></div>
								{:else}
									<div class="size-6 rounded-full border-2 border-gray-300"></div>
								{/if}
							</div>
							<div class="flex-1">
								<h3 class="mb-2 text-xl font-semibold">{roiStep.name}</h3>
								{#if roiStep.data}
									<p class="mb-4 text-sm text-gray-600">{roiStep.data}</p>
								{/if}
								{#if roiImageUrl && roiStep.status === 'complete'}
									<div class="flex justify-center">
										<img
											src={roiImageUrl}
											alt="Extracted ROI"
											class="max-h-64 rounded border border-gray-300"
										/>
									</div>
								{/if}
							</div>
						</div>
					</div>
				{/if}
			</div>

			<!-- Full width: Quality Assessment (index 4) -->
			{#if predictionSteps.length > 4}
				{@const qualityStep = predictionSteps[4]}
				<div
					class="rounded-lg border p-6 shadow transition-all {qualityStep.status === 'complete'
						? 'border-green-300 bg-white'
						: qualityStep.status === 'in_progress'
							? 'border-blue-300 bg-blue-50'
							: 'border-gray-200 bg-gray-50'}"
				>
					<div class="flex items-start gap-4">
						<div class="flex size-8 items-center justify-center">
							{#if qualityStep.status === 'complete'}
								<svg
									class="size-6 text-green-600"
									fill="none"
									stroke="currentColor"
									viewBox="0 0 24 24"
								>
									<path
										stroke-linecap="round"
										stroke-linejoin="round"
										stroke-width="2"
										d="M5 13l4 4L19 7"
									></path>
								</svg>
							{:else if qualityStep.status === 'in_progress'}
								<div
									class="size-5 animate-spin rounded-full border-2 border-blue-600 border-t-transparent"
								></div>
							{:else}
								<div class="size-6 rounded-full border-2 border-gray-300"></div>
							{/if}
						</div>
						<div class="flex-1">
							<h3 class="mb-2 text-xl font-semibold">{qualityStep.name}</h3>
							{#if qualityStep.data}
								<div class="text-center">
									<div class="mb-2">
										<span class="text-5xl font-bold text-blue-600">
											{qualityStep.data.split(':')[1].trim()}
										</span>
									</div>
									<p class="text-sm text-gray-600">Quality Score</p>
								</div>
							{/if}
						</div>
					</div>
				</div>
			{/if}
		</div>
	{/if}


</div>
