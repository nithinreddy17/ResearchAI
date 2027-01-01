import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Home from './pages/Home';
import Login from './pages/login';
import Signup from './pages/signup';
import History from './pages/history';
import HistoryDetails from './pages/HistoryDetails';
import Settings from './pages/Settings';
import 'react-toastify/dist/ReactToastify.css';

export default function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/login" element={<Login />} />
        <Route path="/signup" element={<Signup />} />
        <Route path="/history" element={<History />} />
        <Route path="/history/:doc_id" element={<HistoryDetails />} />
        <Route path="/settings" element={<Settings />} />
      </Routes>
    </Router>
  );
}