import React, { useState, useEffect } from "react";
import * as tf from "@tensorflow/tfjs";
import {
  Activity,
  Database,
  TrendingUp,
  AlertCircle,
  CheckCircle,
  Play,
  Brain,
} from "lucide-react";

const augmentProductData = (products) => {
  return products.map((product) => {
    const isRisky = Math.random() < 0.3;

    let baseInv, avgSales, leadTime;

    if (isRisky) {
      avgSales = Math.round(50 + Math.random() * 100);
      baseInv = Math.round(avgSales * 0.5);
      leadTime = Math.round(3 + Math.random() * 7);
    } else {
      avgSales = Math.round(10 + Math.random() * 50);
      baseInv = Math.round(avgSales * 3 + Math.random() * 100);
      leadTime = Math.round(1 + Math.random() * 3);
    }

    return {
      id: product.id,
      name: product.title,
      currentInventory: baseInv,
      averageSalesPerWeek: avgSales,
      daysToReplenish: leadTime,
      reorderPrediction: "Pending",
      mlFeatures: [baseInv, avgSales, leadTime],
    };
  });
};

export default function InventoryPredictor() {
  const [products, setProducts] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [isModelTrained, setIsModelTrained] = useState(false);
  const [model, setModel] = useState(null);
  const [statusMessage, setStatusMessage] = useState("");
  const [isTraining, setIsTraining] = useState(false);

  useEffect(() => {
    const fetchProducts = async () => {
      try {
        const response = await fetch(
          "https://dummyjson.com/products?limit=100"
        );
        const data = await response.json();
        const augmentedProducts = augmentProductData(data.products);

        setProducts(augmentedProducts);
        setIsLoading(false);
      } catch (error) {
        console.error("Error fetching data:", error);
        setStatusMessage("Error fetching product data.");
        setIsLoading(false);
      }
    };
    fetchProducts();
  }, []);

  const trainModel = async () => {
    setIsTraining(true);
    setStatusMessage("Training model... please wait.");
    setIsModelTrained(false);

    setTimeout(async () => {
      // Example training data (stock, avgSales, leadTime)
      const trainingFeatures = tf.tensor2d([
        [20, 50, 3],
        [5, 30, 5],
        [15, 40, 4],
        [8, 60, 2],

        // (Hidden robustness data for dashboard demo)
        [100, 10, 2],
        [200, 5, 5],
        [60, 20, 2],
      ]); // creates a 2D tensor (matrix) from the provided data.

      // Labels: 1= reorder, 0= don't reorder
      const outputLabels = tf.tensor2d([
        [0],
        [1],
        [0],
        [1], // PDF values
        [0],
        [0],
        [0], // Robustness labels
      ]);

      // 1. Create model
      const newModel = tf.sequential();

      newModel.add(
        tf.layers.dense({ inputShape: [3], units: 8, activation: "relu" })
      );

      newModel.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));

      // 2. Compile model
      newModel.compile({
        optimizer: "adam",
        loss: "binaryCrossentropy",
        metrics: ["accuracy"],
      });

      // 3. Train model
      await newModel.fit(trainingFeatures, outputLabels, {
        epochs: 200,
        shuffle: true,
      });

      setModel(newModel);
      setIsModelTrained(true);
      setIsTraining(false);
      setStatusMessage("Model trained successfully. Ready to predict.");
    }, 100);
  };

  const makePredictions = async () => {
    if (!model) {
      setStatusMessage("Please train the model first.");
      return;
    }

    const updatedProducts = products.map((product) => {
      // 4. Predict a new product
      const featuresTensor = tf.tensor2d([product.mlFeatures]);
      const result = model.predict(featuresTensor);
      const value = result.dataSync()[0];

      featuresTensor.dispose();
      result.dispose();

      const suggestion = value >= 0.5 ? "REORDER" : "Sufficient";

      return {
        ...product,
        reorderPrediction: suggestion,
      };
    });

    setProducts(updatedProducts);
    setStatusMessage("Predictions updated for all inventory items.");
  };

  if (isLoading) {
    return (
      <div className="ip-loading">
        <Activity className="ip-animate-spin" /> Loading inventory data...
      </div>
    );
  }

  return (
    <div className="ip-wrapper">
      <div className="ip-container">
        {/* Header Section */}
        <header className="ip-header">
          <h1>Inventory Predictor</h1>
          <p>Machine Learning Inventory Optimization</p>
        </header>

        {/* Control Panel */}
        <div className="ip-card ip-card-centered">
          <div className="ip-controls">
            <button
              onClick={trainModel}
              disabled={isModelTrained || isTraining}
              className={`ip-btn ${isModelTrained ? "" : "ip-btn-primary"}`}
            >
              {isTraining ? (
                <Activity className="ip-animate-spin ip-icon" />
              ) : (
                <Brain className="ip-icon" />
              )}
              {isModelTrained
                ? "Model Trained"
                : isTraining
                ? "Training..."
                : "Train Model"}
            </button>

            <div className="ip-divider">|</div>

            <button
              onClick={makePredictions}
              disabled={!isModelTrained}
              className={`ip-btn ${!isModelTrained ? "" : "ip-btn-success"}`}
            >
              <Play className="ip-icon" />
              Run Predictions
            </button>
          </div>

          <div
            className={`ip-status ${
              statusMessage.includes("Error") ? "error" : ""
            }`}
          >
            {statusMessage || "System ready. Awaiting user input."}
          </div>
        </div>

        {/* Data Table */}
        <div className="ip-card" style={{ padding: 0, overflow: "hidden" }}>
          <div className="ip-table-wrapper">
            <table className="ip-table">
              <thead>
                <tr>
                  <th>Product Name</th>
                  <th>Inventory</th>
                  <th>Avg. Sales/Week</th>
                  <th>Lead Time</th>
                  <th style={{ textAlign: "right" }}>Status</th>
                </tr>
              </thead>
              <tbody>
                {products.map((p) => (
                  <tr key={p.id}>
                    <td className="ip-product-name">{p.name}</td>
                    <td>
                      <div className="ip-cell-flex">
                        <Database className="ip-cell-icon" />
                        {p.currentInventory}
                      </div>
                    </td>
                    <td>
                      <div className="ip-cell-flex">
                        <TrendingUp className="ip-cell-icon" />
                        {p.averageSalesPerWeek}
                      </div>
                    </td>
                    <td>{p.daysToReplenish} days</td>
                    <td style={{ textAlign: "right" }}>
                      <span
                        className={`ip-badge ${
                          p.reorderPrediction === "REORDER"
                            ? "ip-badge-reorder"
                            : p.reorderPrediction === "Sufficient"
                            ? "ip-badge-sufficient"
                            : "ip-badge-pending"
                        }`}
                      >
                        {p.reorderPrediction === "REORDER" && (
                          <AlertCircle
                            className="ip-icon"
                            style={{ width: 12, height: 12, marginRight: 4 }}
                          />
                        )}
                        {p.reorderPrediction === "Sufficient" && (
                          <CheckCircle
                            className="ip-icon"
                            style={{ width: 12, height: 12, marginRight: 4 }}
                          />
                        )}
                        {p.reorderPrediction}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {products.length === 0 && !isLoading && (
            <div className="ip-empty-state">No products found.</div>
          )}
        </div>

        <div className="ip-footer">
          Showing {products.length} items from mock database
        </div>
      </div>
    </div>
  );
}
