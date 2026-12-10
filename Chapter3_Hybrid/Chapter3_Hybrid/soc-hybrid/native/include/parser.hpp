// include/parser.hpp
#pragma once
#include "common.hpp"
#include "cube_model.hpp"
#include "indexing.cuh"
#include <string>
#include <vector>
#include <sstream>
#include <stdexcept>
#include <iostream>

namespace soc::parser {

inline uint8_t parseMove(const std::string& token) {
    if (token.empty()) throw std::invalid_argument("Empty token");
    Face f;
    switch (token[0]) {
        case 'U': f = Face::U; break;
        case 'D': f = Face::D; break;
        case 'L': f = Face::L; break;
        case 'R': f = Face::R; break;
        case 'F': f = Face::F; break;
        case 'B': f = Face::B; break;
        default: throw std::invalid_argument("Invalid face: " + token);
    }
    
    int amount = 0; // CW
    if (token.length() > 1) {
        if (token[1] == '2') amount = 1; // Half turn
        else if (token[1] == '\'' || token[1] == '3') amount = 2; // CCW Prime
        else throw std::invalid_argument("Invalid modifier: " + token);
    }
    return moveOf(f, amount);
}

inline std::vector<uint8_t> parseScramble(const std::string& scramble) {
    std::vector<uint8_t> moves;
    std::stringstream ss(scramble);
    std::string token;
    while (ss >> token) {
        moves.push_back(parseMove(token));
    }
    return moves;
}

inline uint32_t applyScrambleToCornerCenter(const std::string& scramble) {
    std::vector<uint8_t> moves = parseScramble(scramble);
    const model::MoveTables& tables = model::MoveTables::get();
    
    uint32_t currentState = 0; // Identity state
    for (uint8_t mv : moves) {
        currentState = indexing::getNextCornerCenter(currentState, mv, tables);
    }
    return currentState;
}

inline uint32_t applyScrambleToEdge(const std::string& scramble) {
    std::vector<uint8_t> moves = parseScramble(scramble);
    const model::MoveTables& tables = model::MoveTables::get();
    
    uint32_t currentState = 0; // Identity state
    for (uint8_t mv : moves) {
        currentState = indexing::getNextEdge(currentState, mv, tables);
    }
    return currentState;
}

inline model::EdgeMove applyScrambleToFullEdges(const std::string& scramble) {
    std::vector<uint8_t> moves = parseScramble(scramble);
    const model::MoveTables& tables = model::MoveTables::get();
    
    model::EdgeMove currentState{};
    for (int i = 0; i < 12; ++i) { currentState.perm[i] = i; currentState.flip[i] = 0; }
    
    for (uint8_t mv : moves) {
        currentState = model::detail::composeEdge(tables.edge[mv], currentState);
    }
    return currentState;
}

inline void printSequence(const std::vector<uint8_t>& moves) {
    const char* faceNames = "UDLRFB";
    const char* modifiers[] = {"", "2", "'"};
    for (uint8_t mv : moves) {
        std::cout << faceNames[mv / 3] << modifiers[mv % 3] << " ";
    }
    std::cout << "\n";
}

} // namespace soc::parser