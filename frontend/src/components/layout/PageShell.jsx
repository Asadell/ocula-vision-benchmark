// src/components/layout/PageShell.jsx
export default function PageShell({ children }) {
  return (
    <main style={{
      maxWidth: '1280px',
      margin: '0 auto',
      padding: '80px 2rem 4rem',
      minHeight: '100vh',
    }}>
      {children}
    </main>
  )
}
