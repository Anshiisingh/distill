import type { NextConfig } from "next";

const config: NextConfig = {
  output: "export",
  trailingSlash: true,
  // During development the API runs on its own port.
  ...(process.env.NODE_ENV === "development" && {
    output: undefined,
    rewrites: async () => [{ source: "/api/:path*", destination: "http://localhost:8000/api/:path*" }],
  }),
};

export default config;
