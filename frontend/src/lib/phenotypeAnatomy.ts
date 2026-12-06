/**
 * Literature-typical chronic damage / sensitivity sites by respiratory phenotype.
 * Used only for anatomical overlay on the Lung Twin page — not clinical diagnosis.
 *
 * Sources (summary):
 * - Smoking / COPD: upper-lobe centrilobular emphysema + small-airway disease
 * - Asthma: bronchial / bronchiolar wall inflammation (airways, not alveolar destruction)
 * - Allergic rhinitis: extrathoracic / nasopharyngeal mucosa
 * - Elderly: mild diffuse + preferential lower-lobe involvement
 */

export type LungZone =
  | "extrathoracic"
  | "bronchial"
  | "bronchiolar"
  | "rul" // right upper lobe
  | "rml"
  | "rll"
  | "lul"
  | "lll";

export interface PhenotypeDamage {
  zones: LungZone[];
  intensity: number; // 0–1 opacity multiplier for maroon overlay
  note: string;
}

const NONE: PhenotypeDamage = {
  zones: [],
  intensity: 0,
  note: "No chronic structural damage pattern applied for this phenotype.",
};

export const PHENOTYPE_DAMAGE: Record<string, PhenotypeDamage> = {
  healthy: NONE,
  athlete: NONE,
  pregnant: NONE,
  child: {
    zones: ["extrathoracic"],
    intensity: 0.18,
    note: "Paediatric airways show higher extrathoracic capture sensitivity (not structural damage).",
  },
  smoker: {
    zones: ["rul", "lul", "bronchial", "bronchiolar"],
    intensity: 0.85,
    note: "Current smoking: upper-lobe centrilobular pattern and bronchial / small-airway involvement.",
  },
  ex_smoker: {
    zones: ["rul", "lul", "bronchial"],
    intensity: 0.45,
    note: "Former smoker: residual upper-lobe and bronchial change at reduced intensity.",
  },
  copd: {
    zones: ["rul", "lul", "bronchiolar", "bronchial"],
    intensity: 0.9,
    note: "COPD: upper-lobe emphysema pattern with bronchiolar (small-airway) disease.",
  },
  mild_asthma: {
    zones: ["bronchial", "bronchiolar"],
    intensity: 0.4,
    note: "Mild asthma: bronchial and bronchiolar wall inflammation (airways).",
  },
  moderate_asthma: {
    zones: ["bronchial", "bronchiolar"],
    intensity: 0.7,
    note: "Moderate–severe asthma: stronger bronchial / bronchiolar involvement.",
  },
  allergic_rhinitis: {
    zones: ["extrathoracic"],
    intensity: 0.55,
    note: "Allergic rhinitis: extrathoracic (nasopharyngeal) mucosa emphasis.",
  },
  elderly: {
    zones: ["rll", "lll", "rul", "lul"],
    intensity: 0.35,
    note: "Older adult: mild diffuse parenchymal emphasis with lower-lobe bias.",
  },
};

export function damageFor(phenotype: string): PhenotypeDamage {
  return PHENOTYPE_DAMAGE[phenotype] ?? NONE;
}

/** Map ICRP regional keys to lobe / airway SVG zones for trip dose colouring. */
export const REGION_TO_ZONES: Record<string, LungZone[]> = {
  extrathoracic: ["extrathoracic"],
  bronchial: ["bronchial"],
  bronchiolar: ["bronchiolar"],
  alveolar: ["rul", "rml", "rll", "lul", "lll"],
};
