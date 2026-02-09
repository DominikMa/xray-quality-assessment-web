/**
 * Model configuration and prediction result types
 */

export type BodyPart = 'ankle' | 'knee' | 'wrist';
export type View = 'ap' | 'lat';
export type Laterality = 'left' | 'right';

/**
 * Model paths configuration
 */
export interface ModelPaths {
	bodyPart: string;
	view: (bodyPart: BodyPart) => string;
	laterality: (bodyPart: BodyPart, view: View) => string;
	roi: (bodyPart: BodyPart, view: View) => string;
	quality: (bodyPart: BodyPart, view: View) => string;
}

/**
 * Class mapping for classification models
 */
export interface ClassMap {
	[key: number]: string;
}

