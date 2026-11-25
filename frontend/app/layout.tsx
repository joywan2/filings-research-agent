import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Filings Research Agent",
  description: "Deep-research agent over SEC 10-K filings with verified citations",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
