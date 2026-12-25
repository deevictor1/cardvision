export interface CentringMeasured {
  manual_review: false;
  borders_px: Record<'left' | 'right' | 'top' | 'bottom', number>;
  borders_mm: Record<'left' | 'right' | 'top' | 'bottom', number>;
  horizontal_centring: [number, number];
  vertical_centring: [number, number];
  inner_boundary: [number, number, number, number];
  confidence: number;
}

export interface CentringManualReview {
  manual_review: true;
  reason: string;
}

export type Centring = CentringMeasured | CentringManualReview;

export interface AnalysisResult {
  card_detected: boolean;
  centring: Centring;
  candidate_anomalies: [number, number, number, number][];
  note: string;
  warped_image: string | null;
  annotated_image: string | null;
}

const API_BASE = import.meta.env.VITE_API_BASE ?? '/api';

export async function analyseCard(file: File): Promise<AnalysisResult> {
  const form = new FormData();
  form.append('file', file);
  const response = await fetch(`${API_BASE}/analyse`, {
    method: 'POST',
    body: form,
  });
  if (!response.ok) {
    let detail = `Analysis failed (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // Keep the generic message.
    }
    throw new Error(detail);
  }
  return (await response.json()) as AnalysisResult;
}
