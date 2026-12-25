import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "Distill",
  description: "Turns the repeated work of an AI agent into tested code that knows when it is not sure.",
};

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="mx-auto flex max-w-[1240px] items-center justify-between px-4 py-4 sm:px-8">
          <Link href="/" className="text-xl font-semibold tracking-tight">Distill</Link>
          <nav className="flex gap-6 text-[15px]">
            <Link href="/" className="py-2 underline-offset-4 hover:underline">Jobs</Link>
            <Link href="/results/" className="py-2 underline-offset-4 hover:underline">Test results</Link>
          </nav>
        </header>
        {children}
      </body>
    </html>
  );
}
