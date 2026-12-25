import { useMemo, useRef, useState } from 'react';
import { analyseCard, type AnalysisResult } from './api';

type Verdict = 'pending' | 'confirmed' | 'rejected';

const SIDES = ['left', 'right', 'top', 'bottom'] as const;

export default function App() {
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState('');
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [verdicts, setVerdicts] = useState<Verdict[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [activeRegion, setActiveRegion] = useState<number | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const reviewed = useMemo(
    () => verdicts.filter((v) => v !== 'pending').length,
    [verdicts],
  );

  async function handleFile(file: File | undefined) {
    if (!file) return;
    setError(null);
    setResult(null);
    setVerdicts([]);
    setActiveRegion(null);
    setFileName(file.name);
    setOriginalUrl(URL.createObjectURL(file));
    setBusy(true);
    try {
      const analysis = await analyseCard(file);
      setResult(analysis);
      setVerdicts(analysis.candidate_anomalies.map(() => 'pending'));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed.');
    } finally {
      setBusy(false);
    }
  }

  function downloadReport() {
    if (!result) return;
    const { warped_image, annotated_image, ...report } = result;
    void warped_image;
    void annotated_image;
    const payload = {
      ...report,
      human_review: result.candidate_anomalies.map((box, i) => ({
        box,
        verdict: verdicts[i] ?? 'pending',
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'cardvision-report.json';
    link.click();
    URL.revokeObjectURL(url);
  }

  const centring = result?.centring;

  return (
    <main className="page">
      <header className="masthead">
        <div className="brandline">
          <span className="brand">CardVision</span>
          <span className="brand-note">Prototype inspection bench</span>
        </div>
        <div className="intro">
          <h1>
            Measure the border.{' '}
            <span className="circled">
              Question
              <svg viewBox="0 0 220 64" aria-hidden="true" focusable="false">
                <path d="M12 36 C18 12, 82 4, 132 7 C188 10, 214 20, 208 36 C202 54, 132 61, 78 58 C34 56, 7 50, 14 31" />
              </svg>
            </span>{' '}
            the marks.
          </h1>
          <p className="lede">
            CardVision straightens a trading-card photograph, measures the
            printed border where the boundary is reliable, and marks regions
            for a grader to inspect. It does not grade the card.
          </p>
          <dl className="bench-notes">
            <div>
              <dt>Input</dt>
              <dd>One whole card against a contrasting background</dd>
            </div>
            <div>
              <dt>Output</dt>
              <dd>Border measurements and candidate regions for review</dd>
            </div>
            <div>
              <dt>Decision</dt>
              <dd>Confirm or reject every candidate yourself</dd>
            </div>
          </dl>
        </div>

        <section
          className={`dropzone${dragging ? ' dragging' : ''}`}
          aria-label="Upload a card photograph"
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void handleFile(e.dataTransfer.files[0]);
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => void handleFile(e.target.files?.[0])}
          />
          <div className="card-outline" aria-hidden="true">
            <span className="tick tick-tl" />
            <span className="tick tick-tr" />
            <span className="tick tick-bl" />
            <span className="tick tick-br" />
            <span className="outline-label">63.5 × 88.9 mm</span>
          </div>
          <p className="drop-title">{fileName || 'Place a card photograph here'}</p>
          <button type="button" onClick={() => inputRef.current?.click()}>
            {busy ? 'Analysing photograph' : 'Choose photograph'}
          </button>
          <p className="hint">JPG or PNG. Keep all four corners in frame.</p>
        </section>
      </header>

      {error && <p className="banner error">{error}</p>}
      {busy && <p className="banner">Detecting card and measuring centring…</p>}

      {result && !result.card_detected && (
        <p className="banner warn">
          No card boundary was reliably detected, so this photograph is
          flagged for manual review. Try a contrasting background with the
          whole card in frame.
        </p>
      )}

      {result?.card_detected && (
        <>
          <section className="views">
            <figure className="view">
              <figcaption>Original photograph</figcaption>
              {originalUrl && <img src={originalUrl} alt="Uploaded card" />}
            </figure>
            <figure className="view">
              <figcaption>Perspective-corrected card</figcaption>
              {result.warped_image && (
                <img src={result.warped_image} alt="Corrected card" />
              )}
            </figure>
          </section>

          <section className="ledger">
            <h2>Centring analysis</h2>
            {centring && !centring.manual_review ? (
              <div className="ledger-grid">
                <table>
                  <tbody>
                    {SIDES.map((side) => (
                      <tr key={side}>
                        <th>{side[0].toUpperCase() + side.slice(1)} border</th>
                        <td>{centring.borders_mm[side].toFixed(1)} mm</td>
                      </tr>
                    ))}
                    <tr>
                      <th>Horizontal centring</th>
                      <td>
                        {centring.horizontal_centring[0].toFixed(1)} /{' '}
                        {centring.horizontal_centring[1].toFixed(1)}
                      </td>
                    </tr>
                    <tr>
                      <th>Vertical centring</th>
                      <td>
                        {centring.vertical_centring[0].toFixed(1)} /{' '}
                        {centring.vertical_centring[1].toFixed(1)}
                      </td>
                    </tr>
                    <tr>
                      <th>Confidence</th>
                      <td>{centring.confidence.toFixed(2)}</td>
                    </tr>
                  </tbody>
                </table>
                <div className="chart" aria-label="Measured border widths">
                  {SIDES.map((side) => (
                    <div className="bar-row" key={side}>
                      <span>{side}</span>
                      <div className="bar-track">
                        <div
                          className="bar"
                          style={{
                            width: `${Math.min(100, centring.borders_mm[side] * 20)}%`,
                          }}
                        />
                      </div>
                      <strong>{centring.borders_mm[side].toFixed(1)} mm</strong>
                    </div>
                  ))}
                  <p className="hint">
                    Millimetres assume a standard 63.5 × 88.9 mm card.
                  </p>
                </div>
              </div>
            ) : (
              <p className="banner warn">
                Inner artwork boundary not reliably detected. No centring
                measurement is reported. Flagged for manual review.
              </p>
            )}
          </section>

          <section className="ledger">
            <h2>Candidate anomalies</h2>
            <p>
              {result.candidate_anomalies.length} candidate{' '}
              {result.candidate_anomalies.length === 1 ? 'region' : 'regions'}{' '}
              highlighted in red.
              
              These are not verified defects: printed
              text, artwork, lighting and reflections can all produce false
              positives. Confirm or reject each one. Human judgement stays
              central.
            </p>
            <div className="review-grid">
              <figure>
                <div className="annotated-wrap">
                  {result.annotated_image && (
                    <img
                      src={result.annotated_image}
                      alt="Card with numbered candidate anomalies highlighted"
                    />
                  )}
                  {result.candidate_anomalies.map((box, i) => (
                    <span
                      key={i}
                      className={`region-overlay${activeRegion === i ? ' active' : ''}`}
                      style={{
                        left: `${(box[0] / 630) * 100}%`,
                        top: `${(box[1] / 880) * 100}%`,
                        width: `${(box[2] / 630) * 100}%`,
                        height: `${(box[3] / 880) * 100}%`,
                      }}
                      aria-hidden="true"
                    />
                  ))}
                </div>
                <figcaption>
                  Numbers on the card match the region list. Green rectangle,
                  when shown, is the measured inner boundary.
                </figcaption>
              </figure>
              <div>
                <p className="hint">
                  Reviewed {reviewed} of {result.candidate_anomalies.length}
                </p>
                <ul className="candidates">
                  {result.candidate_anomalies.map((box, i) => (
                    <li
                      key={i}
                      className={`${verdicts[i]}${activeRegion === i ? ' active' : ''}`}
                      onMouseEnter={() => setActiveRegion(i)}
                      onMouseLeave={() => setActiveRegion(null)}
                      onFocus={() => setActiveRegion(i)}
                      onBlur={() => setActiveRegion(null)}
                    >
                      <span>
                        Region {i + 1}, x {box[0]}, y {box[1]}, {box[2]} by {box[3]} px
                        {verdicts[i] !== 'pending' && (
                          <strong className="verdict-label">
                            {verdicts[i] === 'confirmed' ? 'Confirmed' : 'Rejected'}
                          </strong>
                        )}
                      </span>
                      <span className="actions">
                        <button
                          type="button"
                          className={verdicts[i] === 'confirmed' ? 'selected confirm' : 'confirm'}
                          aria-pressed={verdicts[i] === 'confirmed'}
                          // onClick={() =>
                          //   setVerdicts((v) =>
                          //     v.map((old, j) => (j === i ? 'confirmed' : old)),
                          //   )
                          // }
                          onClick={() => {
                            setActiveRegion(i);
                            setVerdicts((v) =>
                              v.map((old, j) => (j === i ? 'confirmed' : old)),
                            );
                          }}
                        >
                          {verdicts[i] === 'confirmed' ? 'Confirmed' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          className={verdicts[i] === 'rejected' ? 'selected reject' : 'reject'}
                          aria-pressed={verdicts[i] === 'rejected'}
                          // onClick={() =>
                          //   setVerdicts((v) =>
                          //     v.map((old, j) => (j === i ? 'rejected' : old)),
                          //   )
                          // }
                          onClick={() => {
                            setActiveRegion(i);
                            setVerdicts((v) =>
                              v.map((old, j) => (j === i ? 'rejected' : old)),
                            );
                          }}
                        >
                          {verdicts[i] === 'rejected' ? 'Rejected' : 'Reject'}
                        </button>
                      </span>
                    </li>
                  ))}
                </ul>
                <div className="downloads">
                  <button type="button" onClick={downloadReport}>
                    Download JSON report
                  </button>
                  {result.annotated_image && (
                    <a
                      className="button-link"
                      href={result.annotated_image}
                      download="cardvision-annotated.png"
                    >
                      Download annotated image
                    </a>
                  )}
                </div>
              </div>
            </div>
          </section>
        </>
      )}

      <footer>
        <p>
          Prototype record. Measurements are reported only when the inner
          boundary is reliable; candidate regions are not verified defects.
        </p>
      </footer>
    </main>
  );
}