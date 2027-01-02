import React, { useEffect, useState } from "react";

function FieldList({ item, exclude = [] }) {
  const excluded = new Set(exclude);
  const fields = Object.entries(item ?? {}).filter(
    ([key]) => !excluded.has(key)
  );

  if (fields.length === 0) {
    return <p className="text-body-secondary mb-0">No fields returned.</p>;
  }

  return (
    <dl className="row mb-0">
      {fields.map(([key, value]) => (
        <React.Fragment key={key}>
          <dt className="col-sm-3 text-capitalize">
            {key.replace(/_/g, " ")}
          </dt>
          <dd className="col-sm-9">
            {value !== null && typeof value === "object" ? (
              <pre
                className="small bg-body-tertiary p-2 rounded text-wrap"
                style={{ overflowWrap: "anywhere" }}
              >
                {JSON.stringify(value, null, 2)}
              </pre>
            ) : (
              String(value ?? "null")
            )}
          </dd>
        </React.Fragment>
      ))}
    </dl>
  );
}

function RecordsTable({ records }) {
  if (!records.length) {
    return <p className="text-body-secondary">No records.</p>;
  }

  const excludedFields = new Set(["id", "episode_id"]);
  const columns = [
    ...new Set(records.flatMap((record) => Object.keys(record))),
  ].filter((field) => !excludedFields.has(field));

  function displayValue(value) {
    if (value === null || value === undefined) return "—";
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
  }

  return (
    <div
      className="border rounded"
      style={{ maxHeight: "420px", overflow: "auto" }}
    >
      <table
        className="table table-sm table-striped table-hover mb-0"
        style={{ minWidth: "max-content" }}
      >
        <thead>
          <tr>
            {columns.map((field) => (
              <th
                key={field}
                scope="col"
                style={{
                  position: "sticky",
                  top: 0,
                  zIndex: 2,
                  backgroundColor: "var(--bs-tertiary-bg)",
                }}
              >
                {field.replace(/_/g, " ")}
              </th>
            ))}
          </tr>
        </thead>

        <tbody>
          {records.map((record, index) => (
            <tr key={record.id ?? index}>
              {columns.map((field) => (
                <td
                  key={field}
                  className="text-break"
                  style={{ maxWidth: "32rem" }}
                >
                  {displayValue(record[field])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RecordDetails({ record, index }) {
  const title =
    record.step_index !== undefined
      ? `Record at step ${record.step_index}`
      : `Record ${index + 1}`;

  return (
    <details className="border rounded mb-2">
      <summary className="p-2 bg-body-tertiary">{title}</summary>
      <div className="p-3">
        <FieldList item={record} />
      </div>
    </details>
  );
}

function EpisodeDetails({ episode, index }) {
  const records = Array.isArray(episode.records) ? episode.records : [];
  const title = `Episode ${episode.id ?? index + 1}`;

  return (
    <details className="border rounded mb-3">
      <summary className="p-2">
        <strong>{title}</strong>
        <span className="badge text-bg-secondary ms-2">
          {records.length} record{records.length === 1 ? "" : "s"}
        </span>
      </summary>

      <div className="p-3">
        <FieldList item={episode} exclude={["records"]} />

        <h6 className="mt-3">Records</h6>
        <RecordsTable records={records} />
      </div>
    </details>
  );
}

function EpisodeDetailsOld({ episode, index }) {
  const records = Array.isArray(episode.records) ? episode.records : [];
  const title = `Episode ${episode.id ?? index + 1}`;

  return (
    <details className="border rounded mb-3">
      <summary className="p-2">
        <strong>{title}</strong>
        <span className="badge text-bg-secondary ms-2">
          {records.length} record{records.length === 1 ? "" : "s"}
        </span>
      </summary>

      <div className="p-3">
        <FieldList item={episode} exclude={["records"]} />

        <h6 className="mt-3">Records</h6>
        {records.length ? (
          records.map((record, recordIndex) => (
            <RecordDetails
              key={record.id ?? record.step_index ?? recordIndex}
              record={record}
              index={recordIndex}
            />
          ))
        ) : (
          <p className="text-body-secondary">No records.</p>
        )}
      </div>
    </details>
  );
}

function SessionDetails({ session, index }) {
  const episodes = Array.isArray(session.episodes) ? session.episodes : [];
  const title = `Session ${session.id ?? index + 1}`;

  return (
    <details className="border rounded mb-3">
      <summary className="p-2">
        <strong>{title}</strong>
        <span className="badge text-bg-secondary ms-2">
          {episodes.length} episode{episodes.length === 1 ? "" : "s"}
        </span>
      </summary>

      <div className="p-3">
        <FieldList item={session} exclude={["episodes"]} />

        <h6 className="mt-3">Episodes</h6>
        {episodes.length ? (
          episodes.map((episode, episodeIndex) => (
            <EpisodeDetails
              key={episode.id ?? episodeIndex}
              episode={episode}
              index={episodeIndex}
            />
          ))
        ) : (
          <p className="text-body-secondary">No episodes.</p>
        )}
      </div>
    </details>
  );
}

function ExperimentDetails({ experiment, index }) {
  const sessions = Array.isArray(experiment.sessions)
    ? experiment.sessions
    : [];
  const title = experiment.name || `Experiment ${experiment.id ?? index + 1}`;

  return (
    <details className="card mb-3">
      <summary className="card-header">
        <strong>{title}</strong>
        <span className="badge text-bg-primary ms-2">
          {sessions.length} session{sessions.length === 1 ? "" : "s"}
        </span>
      </summary>

      <div className="card-body">
        <FieldList item={experiment} exclude={["sessions"]} />

        <h5 className="mt-4">Sessions</h5>
        {sessions.length ? (
          sessions.map((session, sessionIndex) => (
            <SessionDetails
              key={session.id ?? sessionIndex}
              session={session}
              index={sessionIndex}
            />
          ))
        ) : (
          <p className="text-body-secondary">No sessions.</p>
        )}
      </div>
    </details>
  );
}

export default function Overview({ apiUrl }) {
  const [experiments, setExperiments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();

    async function loadOverview() {
      try {
        const response = await fetch(apiUrl, {
          headers: { Accept: "application/json" },
          signal: controller.signal,
        });

        if (!response.ok) {
          throw new Error(`Request failed: HTTP ${response.status}`);
        }

        const payload = await response.json();

        // Supports either a list or { "experiments": [...] }.
        const rows = Array.isArray(payload) ? payload : payload.experiments;

        if (!Array.isArray(rows)) {
          throw new Error("The API response is not an experiment list.");
        }

        setExperiments(rows);
      } catch (err) {
        if (err.name !== "AbortError") {
          setError(err.message);
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    }

    loadOverview();
    return () => controller.abort();
  }, [apiUrl]);

  if (loading) {
    return <p className="p-3">Loading experiments…</p>;
  }

  if (error) {
    return <div className="alert alert-danger mt-3">{error}</div>;
  }

  return (
    <section className="py-3">
      <h2>Experiment overview</h2>

      {experiments.length ? (
        experiments.map((experiment, index) => (
          <ExperimentDetails
            key={experiment.id ?? index}
            experiment={experiment}
            index={index}
          />
        ))
      ) : (
        <p className="text-body-secondary">No experiments found.</p>
      )}
    </section>
  );
}