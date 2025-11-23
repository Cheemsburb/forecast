import React, { useState, useEffect } from "react";
import * as tf from "@tensorflow/tfjs";

// --- Custom Data Structure & Utility Functions ---

// The FakeStoreAPI data needs augmentation for the ML model
const augmentProductData = (products) => {
  return products.map((product) => {
    // Generate synthetic inventory/sales/lead data based on product price/ID
    const baseInv = Math.round(product.price * 2.5 + product.id * 5);
    const avgSales = Math.round(baseInv * (0.1 + Math.random() * 0.2)); // 10-30% of inventory
    const leadTime = Math.round(1 + Math.random() * 5); // 1 to 6 days

    return {
      id: product.id,
      name: product.title.substring(0, 40) + "...", // Shorten title for table
      currentInventory: baseInv,
      averageSalesPerWeek: avgSales,
      daysToReplenish: leadTime,
      // Placeholder for ML prediction
      reorderPrediction: "Pending",
      // The features we feed to the ML model
      mlFeatures: [baseInv, avgSales, leadTime],
    };
  });
};

// --- Main Component ---

export default function InventoryPredictor() {
  const [products, setProducts] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [isModelTrained, setIsModelTrained] = useState(false);
  const [model, setModel] = useState(null);

  // --- Data Fetching (runs once on component mount) ---
  useEffect(() => {
    const fetchProducts = async () => {
      try {
        // Fetch up to 100 products. The FakeStoreAPI provides up to 150
        const response = await fetch(
          "https://fakestoreapi.com/products?limit=100"
        );
        const json = await response.json();

        // Augment data and store it
        const augmentedProducts = augmentProductData(json);
        setProducts(augmentedProducts);
        setIsLoading(false);
      } catch (error) {
        console.error("Error fetching data:", error);
        setIsLoading(false);
      }
    };
    fetchProducts();
  }, []);

  // --- Step 2: Training the Model (See section 2.1) ---
  const trainModel = async () => {
    setIsModelTrained(false);

    // --- Sample Training Data (Same as in the document, for a binary classification) ---
    // Features: [Current Stock, Avg Sales, Lead Time]
    const trainingFeatures = tf.tensor2d([
      [20, 50, 3], // High Sales, Low Stock Risk -> Don't Reorder (0)
      [5, 30, 5], // Low Stock, High Sales Risk -> Reorder (1)
      [15, 40, 4], // Balanced -> Don't Reorder (0)
      [8, 60, 2], // Low Stock, High Sales Risk -> Reorder (1)
    ]);
    // Labels: [Don't Reorder (0)], [Reorder (1)], [Don't Reorder (0)], [Reorder (1)]
    const outputLabels = tf.tensor2d([[0], [1], [0], [1]]);

    // 1. Create model (Sequential model)
    const newModel = tf.sequential();
    newModel.add(
      tf.layers.dense({ inputShape: [3], units: 8, activation: "relu" })
    ); // Input is 3 features
    newModel.add(tf.layers.dense({ units: 1, activation: "sigmoid" })); // Output is a probability (0 to 1)

    // 2. Compile model
    newModel.compile({
      optimizer: "adam",
      loss: "binaryCrossentropy", // Use for 0/1 classification
      metrics: ["accuracy"],
    });

    // 3. Train model
    await newModel.fit(trainingFeatures, outputLabels, {
      epochs: 200,
      shuffle: true,
    });

    setModel(newModel);
    setIsModelTrained(true);
    alert("Model trained successfully! Ready to predict.");
  };

  // --- Step 3: Making Predictions (See section 2.2) ---
  const makePredictions = async () => {
    if (!model) {
      alert("Please train the model first!");
      return;
    }

    const updatedProducts = products.map((product) => {
      // 1. Convert the product's features to a TensorFlow tensor
      const featuresTensor = tf.tensor2d([product.mlFeatures]);

      // 2. Predict using the trained model
      const result = model.predict(featuresTensor);

      // 3. Extract the value and dispose of the tensor to prevent memory leaks
      const value = result.dataSync()[0]; // Use dataSync for synchronous read
      featuresTensor.dispose();
      result.dispose();

      // 4. Determine reorder suggestion (0.5 is the classification threshold)
      const suggestion = value >= 0.5 ? "🔴 REORDER" : "✅ No Reorder";

      return {
        ...product,
        reorderPrediction: suggestion,
      };
    });

    setProducts(updatedProducts);
  };

  // --- Rendering the Dashboard ---
  if (isLoading) {
    return <div style={{ padding: 20 }}>Loading products from API...</div>;
  }

  return (
    <div style={{ padding: 20, fontFamily: "Arial, sans-serif" }}>
      <h2>📊 Inventory Reorder Predictor Dashboard</h2>
      <p>
        **Goal:** Predict if a product needs reordering (1) or not (0) based on
        **Inventory, Sales, and Lead Time**.
      </p>

      <div
        style={{
          margin: "15px 0",
          border: "1px solid #ccc",
          padding: "10px",
          display: "flex",
          gap: "15px",
          alignItems: "center",
        }}
      >
        <button
          onClick={trainModel}
          disabled={isModelTrained}
          style={{
            padding: "10px 15px",
            background: "#007bff",
            color: "white",
            border: "none",
            cursor: "pointer",
          }}
        >
          {isModelTrained ? "Model Trained" : "1. Train Model"}
        </button>
        <button
          onClick={makePredictions}
          disabled={!isModelTrained}
          style={{
            padding: "10px 15px",
            background: isModelTrained ? "#28a745" : "#6c757d",
            color: "white",
            border: "none",
            cursor: "pointer",
          }}
        >
          2. Run Predictions on 100 Products
        </button>
        <span
          style={{
            fontWeight: "bold",
            color: isModelTrained ? "green" : "red",
          }}
        >
          Status:{" "}
          {isModelTrained ? "Ready for Prediction" : "Model needs training"}
        </span>
      </div>

      {/* --- Dashboard Table --- */}
      <table
        style={{ width: "100%", borderCollapse: "collapse", marginTop: "20px" }}
      >
        <thead>
          <tr style={{ background: "#f8f9fa" }}>
            <th style={tableHeaderStyle}>Product Name</th>
            <th style={tableHeaderStyle}>Current Inventory</th>
            <th style={tableHeaderStyle}>Avg. Weekly Sales</th>
            <th style={tableHeaderStyle}>Lead Time (Days)</th>
            <th style={tableHeaderStyle}>Reorder Prediction</th>
          </tr>
        </thead>
        <tbody>
          {products.map((p) => (
            <tr key={p.id} style={{ borderBottom: "1px solid #eee" }}>
              <td style={tableCellStyle}>{p.name}</td>
              <td style={tableCellStyle}>{p.currentInventory}</td>
              <td style={tableCellStyle}>{p.averageSalesPerWeek}</td>
              <td style={tableCellStyle}>{p.daysToReplenish}</td>
              <td
                style={{
                  ...tableCellStyle,
                  fontWeight: "bold",
                  color: p.reorderPrediction === "🔴 REORDER" ? "red" : "green",
                }}
              >
                {p.reorderPrediction}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// Simple styling object for the table (can be moved to App.css)
const tableHeaderStyle = {
  padding: "12px 8px",
  textAlign: "left",
  border: "1px solid #ddd",
};

const tableCellStyle = {
  padding: "10px 8px",
  border: "1px solid #ddd",
};
