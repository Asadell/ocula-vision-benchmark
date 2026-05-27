// src/App.jsx
import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Navbar from './components/layout/Navbar.jsx'
import PageShell from './components/layout/PageShell.jsx'
import Home from './pages/Home.jsx'
import Compare from './pages/Compare.jsx'
import YoloWorld from './pages/YoloWorld.jsx'
import Yoloe from './pages/Yoloe.jsx'
import GroundingDino from './pages/GroundingDino.jsx'
import GroundedSam from './pages/GroundedSam.jsx'
import Stream from './pages/Stream.jsx'

export default function App() {
  return (
    <BrowserRouter>
      <Navbar />
      <PageShell>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/compare" element={<Compare />} />
          <Route path="/yolo-world" element={<YoloWorld />} />
          <Route path="/yoloe" element={<Yoloe />} />
          <Route path="/grounding-dino" element={<GroundingDino />} />
          <Route path="/grounded-sam" element={<GroundedSam />} />
          <Route path="/stream" element={<Stream />} />
        </Routes>
      </PageShell>
    </BrowserRouter>
  )
}
