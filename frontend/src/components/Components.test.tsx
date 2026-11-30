import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { apiClient } from "../api/client";
import type {
  AnalyticsResponse,
  ChatResponse,
  ClassifyResponse,
  NewsListResponse,
} from "../types";
import { HighlightKeywords } from "./HighlightKeywords";
import { LabelBadge } from "./LabelBadge";

const emptyAnalytics: AnalyticsResponse = {
  overview: {
    total_items: 0,
    ambiguous_items: 0,
    by_label: {},
    by_source: {},
    recent_runs: [],
  },
  daily_series: [],
  keyword_distribution: {
    keywords: [],
    counts: {},
    percentages: {},
    totals_by_keyword: {},
  },
  protocol_stats: {
    total_records: 0,
    errors_count: 0,
    schemes: {},
    http_versions: {},
    alpn_protocols: {},
    tls_versions: {},
    cipher_suites: {},
    status_codes: {},
    avg_dns_ms: null,
    avg_tls_ms: null,
    avg_ttfb_ms: null,
  },
  model_metrics: null,
  benchmark_summary: null,
  sources_available: [{ name: "g1", source_type: "news" }],
};

describe("Components and interactive views", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders LabelBadge variants and ambiguity indicator", () => {
    const { rerender } = render(<LabelBadge label="Boa" confidence={0.92} />);
    expect(screen.getByText(/Boa/)).toBeInTheDocument();
    expect(screen.getByText(/92/)).toBeInTheDocument();

    rerender(<LabelBadge label="Ruim" confidence={0.48} isAmbiguous />);
    expect(screen.getByText(/Ruim/)).toBeInTheDocument();
    expect(screen.getByText(/Ambíguo/i)).toBeInTheDocument();
  });

  it("highlights environmental keywords with HighlightKeywords", () => {
    render(
      <HighlightKeywords
        text="Expansão da Amazônia reduz risco de queimadas na floresta."
        keywords={["amazônia", "queimadas"]}
      />
    );
    const marks = document.querySelectorAll("mark");
    expect(marks.length).toBe(2);
    expect(marks[0].textContent?.toLowerCase()).toBe("amazônia");
    expect(marks[1].textContent?.toLowerCase()).toBe("queimadas");
  });

  it("handles ClassifierView URL mode validation/submission and ChatView followups", async () => {
    vi.spyOn(apiClient, "getHealth").mockResolvedValue({
      status: "ok",
      model_loaded: true,
      model_name: "neuralmind/bert-large-portuguese-cased",
      total_stored_items: 0,
    });
    vi.spyOn(apiClient, "getAnalytics").mockResolvedValue(emptyAnalytics);

    const mockClassify: ClassifyResponse = {
      label: "Boa",
      confidence: 0.94,
      probabilities: { Boa: 0.94, Ruim: 0.04, Irrelevante: 0.02 },
      is_ambiguous: false,
      ambiguous_reason: null,
      matched_ambiguous_terms: [],
      keywords: [{ keyword: "solar", occurrences: 1 }],
      extracted_title: "Parque solar no Cerrado",
      extracted_text: "Novo parque solar amplia geração limpa.",
      url: "https://portal.test/solar",
      protocol_summary: "HTTPS / ALPN h2 / TLSv1.3",
      network_telemetry: { tls_version: "TLSv1.3", alpn_protocol: "h2" },
      saved_item_id: null,
      created: null,
    };
    const classifySpy = vi.spyOn(apiClient, "classify").mockResolvedValue(mockClassify);

    const mockNews: NewsListResponse = {
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    };
    vi.spyOn(apiClient, "getNews").mockResolvedValue(mockNews);

    const mockChat: ChatResponse = {
      answer: "Há 0 itens monitorados até o momento.",
      intent: "trend_summary",
      mode: "local",
      citations: [],
      classification: null,
      suggested_followups: ["Quais casos de desmatamento foram coletados?"],
    };
    const chatSpy = vi.spyOn(apiClient, "chat").mockResolvedValue(mockChat);

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Classificador IA/i })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Classificador IA/i }));
    const urlTab = await screen.findByRole("tab", { name: /Analisar URL/i });
    fireEvent.click(urlTab);

    const urlInput = await screen.findByPlaceholderText(/https:\/\/g1\.globo\.com/i);
    const classifyForm = urlInput.closest("form");
    expect(classifyForm).not.toBeNull();

    // Submissão sem URL exibe validação local sem chamar a API
    fireEvent.submit(classifyForm!);
    await waitFor(() => {
      expect(screen.getByText(/Informe uma URL/i)).toBeInTheDocument();
    });
    expect(classifySpy).not.toHaveBeenCalled();

    // Submissão com URL válida consulta a API e exibe resultado
    fireEvent.change(urlInput, { target: { value: "https://portal.test/solar" } });
    fireEvent.submit(classifyForm!);

    await waitFor(() => {
      expect(classifySpy).toHaveBeenCalledWith(
        expect.objectContaining({ url: "https://portal.test/solar" })
      );
      expect(screen.getByText(/HTTPS \/ ALPN h2 \/ TLSv1\.3/)).toBeInTheDocument();
      expect(screen.getByText(/amplia geração limpa/i)).toBeInTheDocument();
    });

    // Navega ao ChatBot e envia pergunta + clique em sugestão de acompanhamento
    fireEvent.click(screen.getByRole("button", { name: /ChatBot/i }));
    const chatInput = await screen.findByPlaceholderText(/Pergunte sobre tendências/i);
    const chatForm = chatInput.closest("form");
    expect(chatForm).not.toBeNull();

    fireEvent.change(chatInput, { target: { value: "Como está o acervo hoje?" } });
    fireEvent.submit(chatForm!);

    await waitFor(() => {
      expect(chatSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/Há 0 itens monitorados até o momento/i)).toBeInTheDocument();
    });

    fireEvent.click(
      screen.getByRole("button", { name: /Quais casos de desmatamento foram coletados\?/i })
    );
    await waitFor(() => {
      expect(chatSpy).toHaveBeenCalledTimes(2);
    });
  });
});
