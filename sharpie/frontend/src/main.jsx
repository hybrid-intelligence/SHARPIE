import React from "react";
import { createRoot } from "react-dom/client";
import Overview from "./Overview.jsx";

const element = document.getElementById("overview-root");

if (element) {
  createRoot(element).render(
    <Overview apiUrl={element.dataset.apiUrl} />
  );
}