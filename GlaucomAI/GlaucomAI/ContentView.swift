//
//  ContentView.swift
//  GlaucomAI
//
//  Created by Bryan Han on 2/22/26.
//

import SwiftUI
import UIKit
import PhotosUI

struct ContentView: View {
    @StateObject private var viewModel: ModelViewModel
    @State private var selectedItem: PhotosPickerItem?
    @State private var selectedImage: UIImage?

    init() {
        if let modelViewModel = ModelViewModel() {
            _viewModel = StateObject(wrappedValue: modelViewModel)
        } else {
            fatalError("Failed to initialize ModelViewModel")
        }
    }

    var body: some View {
        ScrollView {
            VStack(spacing: 24) {
                Text("GlaucomAI")
                    .font(.largeTitle)
                    .bold()

                Text(viewModel.predictedLabel)
                    .font(.title2)
                    .multilineTextAlignment(.center)
                    .padding()

                PhotosPicker(
                    selection: $selectedItem,
                    matching: .images,
                    photoLibrary: .shared()
                ) {
                    Label("Add Picture", systemImage: "photo.on.rectangle.angled")
                        .frame(maxWidth: .infinity)
                        .padding()
                }
                .buttonStyle(.borderedProminent)
                .onChange(of: selectedItem) { _, newItem in
                    Task {
                        if let data = try? await newItem?.loadTransferable(type: Data.self),
                           let image = UIImage(data: data) {
                            selectedImage = image
                        } else {
                            selectedImage = nil
                        }
                    }
                }

                if let image = selectedImage {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .frame(maxHeight: 300)
                        .clipShape(RoundedRectangle(cornerRadius: 12))

                    Button("Run Prediction") {
                        viewModel.predict(from: image)
                    }
                    .buttonStyle(.borderedProminent)
                }

                Button("Run Sample Prediction") {
                    runSamplePrediction()
                }
                .buttonStyle(.bordered)
            }
            .padding()
        }
    }

    private func runSamplePrediction() {
        guard let image = UIImage(named: "sample") else {
            viewModel.predictedLabel = "Sample image not found"
            return
        }

        viewModel.predict(from: image)
    }
}

#Preview {
    ContentView()
}
