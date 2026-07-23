import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "HermesBio — Autonomous Biomedical Research Agent",
  description:
    "Submit a biomedical research question and watch 9 specialised AI agents " +
    "search literature, synthesise evidence, design experiments, and generate " +
    "a peer-review-quality research report — fully autonomously.",
  keywords: ["biomedical", "research", "AI", "autonomous agent", "LLM", "NLP"],
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link
          rel="preconnect"
          href="https://fonts.gstatic.com"
          crossOrigin="anonymous"
        />
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="relative z-10 antialiased">{children}</body>
    </html>
  );
}
