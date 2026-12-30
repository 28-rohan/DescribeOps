import "./globals.css";
export const metadata = {
  title: "DescribeOps · Review studio",
  description: "Edit, preview and export timed audio descriptions.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
