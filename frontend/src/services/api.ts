import axios from "axios";

const api = axios.create({
  // Vite forwards /api requests to the backend on port 8000.
  timeout: 120_000,
});

export interface UploadResponse {
  message: string;
  filename: string;
  file_size: number;
  validation: {
    columns: string[];
    row_count: number;
    column_count: number;
  };
  storage: string;
}

export interface MaintenanceRecommendation {
  priority: string;
  actions: unknown[];
}

export interface AnalysisResult {
  analysis_id: number;
  machine_id: string;
  filename: string;
  status: string;
  predicted_fault: string | null;
  fault_distribution: Record<string, number>;
  average_confidence: number | null;
  anomaly_rate: number | null;
  mean_anomaly_score: number | null;
  windows_analyzed: number;
  maintenance_recommendation: MaintenanceRecommendation | null;
  disclaimer?: string;
  created_at?: string;
}

export interface HistoryRecord {
  id: number;
  machine_id: string;
  filename: string;
  status: string;
  predicted_fault: string | null;
  fault_distribution: Record<string, number>;
  average_confidence: number | null;
  anomaly_rate: number | null;
  mean_anomaly_score: number | null;
  windows_analyzed: number;
  maintenance_recommendation: MaintenanceRecommendation | null;
  created_at: string;
}

export interface HistoryResponse {
  total: number;
  history: HistoryRecord[];
}

export async function uploadCsv(
  file: File,
  onProgress?: (percent: number) => void
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post<UploadResponse>(
    "/api/upload",
    formData,
    {
      onUploadProgress: (event) => {
        if (event.total && onProgress) {
          onProgress(
            Math.round((event.loaded / event.total) * 100)
          );
        }
      },
    }
  );

  return response.data;
}

export async function analyzeCsv(
  machineId: string,
  storedFilename: string
): Promise<AnalysisResult> {
  const response = await api.post<AnalysisResult>("/api/analyze", {
    machine_id: machineId,
    stored_filename: storedFilename,
  });

  return response.data;
}

export async function fetchHistory(options?: {
  machineId?: string;
  limit?: number;
}): Promise<HistoryResponse> {
  const response = await api.get<HistoryResponse>("/api/history", {
    params: {
      limit: options?.limit ?? 50,
      ...(options?.machineId
        ? { machine_id: options.machineId }
        : {}),
    },
  });

  return response.data;
}

export function getApiErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const responseData = error.response?.data as
      | { detail?: unknown; message?: unknown }
      | undefined;

    if (typeof responseData?.detail === "string") {
      return responseData.detail;
    }

    if (typeof responseData?.message === "string") {
      return responseData.message;
    }

    if (!error.response) {
      return "Could not reach the backend. Check that it is running.";
    }

    if (error.response.status === 413) {
      return "The file exceeds the 10 MB upload limit.";
    }

    return `The backend returned an error (HTTP ${error.response.status}).`;
  }

  return error instanceof Error
    ? error.message
    : "An unexpected error occurred.";
}