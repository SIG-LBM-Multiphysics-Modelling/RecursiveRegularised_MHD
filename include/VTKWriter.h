#ifndef VTKWRITER_H
#define VTKWRITER_H

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <Kokkos_Core.hpp>

class VTKWriter {
public:
    // 2D MHD write function
    template <typename ViewType>
    static void write(const std::string& filename, const int nx, const int ny, const int nz, 
        ViewType& currentx, ViewType& currenty, ViewType& currentz,
        ViewType& rho, ViewType& bx, ViewType& by, ViewType& bz, 
        ViewType& u, ViewType& v, ViewType& w, 
        ViewType& vorticityx, ViewType& vorticityy, ViewType& vorticityz, 
        const double v0, const double b0, const double rho0, 
        const double Scale_time, const double Scale_magneticfield, const double Scale_velocity)
    {
        std::ofstream output_file(filename);
        if (!output_file.is_open()) return;

        writeHeader(output_file, nx, ny, nz);
        writeCoordinates(output_file, nx, ny, nz);
        writePointData(output_file, nx, ny, nz, currentx, currenty, currentz, 
            rho, bx, by, bz, u, v, w, vorticityx, vorticityy, vorticityz, 
             v0, b0, rho0, Scale_time, Scale_magneticfield, Scale_velocity);

        output_file.close();
    }

private:
    template<typename U>
    static const char* getVTKType(); // Declaration only

    static void writeHeader(std::ofstream& output_file, int nx, int ny, int nz) {
        output_file << "# vtk DataFile Version 3.0\n";
        output_file << "VTK output\n";
        output_file << "ASCII\n";
        output_file << "DATASET RECTILINEAR_GRID\n";
        output_file << "DIMENSIONS " << nx << " " << ny << " " << nz << "\n";
    }

    static void writeCoordinates(std::ofstream& output_file, int nx, int ny, int nz) {
        output_file << "X_COORDINATES " << nx << " float\n";
        for (int i = 0; i < nx; ++i) output_file << i << ' ';
        output_file << "\nY_COORDINATES " << ny << " float\n";
        for (int j = 0; j < ny; ++j) output_file << j << ' ';
        output_file << "\nZ_COORDINATES " << nz << " float\n";
        for (int k = 0; k < nz; ++k) output_file << k << ' ';
        output_file << '\n';
    }

    template <typename ViewType>
    static void writePointData(std::ofstream& output_file, const int nx, const int ny, const int nz, 
        ViewType& currentx, ViewType& currenty, ViewType& currentz,
        ViewType& rho, ViewType& bx, ViewType& by, ViewType& bz, 
        ViewType& u, ViewType& v, ViewType& w, 
        ViewType& vorticityx, ViewType& vorticityy, ViewType& vorticityz, 
        const double v0, const double b0, const double rho0, 
        const double Scale_time, const double Scale_magneticfield, const double Scale_velocity) {

        int total_points = nx * ny * nz;
        output_file << "POINT_DATA " << total_points << '\n';

        /*output_file << "VECTORS current " << getVTKType<typename ViewType::value_type>() << '\n';
        for (int z = 0; z < nz; ++z) 
            for (int j = 0; j < ny; ++j) 
                for (int i = 0; i < nx; ++i) 
                    output_file << currentx(i, j, z)/Scale_time << ' ' <<
                                   currenty(i, j, z)/Scale_time << ' ' << 
                                   currentz(i, j, z)/Scale_time << '\n';
*/

       /* output_file << "SCALARS density " << getVTKType<typename ViewType::value_type>() << "\nLOOKUP_TABLE default\n";
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                if(fabs(rho(i, j)) < 1e-21) rho(i, j) = 0.0;
                output_file << rho(i, j)/rho0 << '\n';
            }
        }
*/
        output_file << "VECTORS magnetic_field " << getVTKType<typename ViewType::value_type>() << '\n';
        for (int z = 0; z < nz; ++z) 
            for (int j = 0; j < ny; ++j) 
                for (int i = 0; i < nx; ++i) 
                    output_file << bx(i, j, z)*Scale_magneticfield << ' ' <<
                                   by(i, j, z)*Scale_magneticfield << ' ' << 
                                   bz(i, j, z)*Scale_magneticfield << '\n';

        output_file << "VECTORS velocity " << getVTKType<typename ViewType::value_type>() << '\n';
        for (int z = 0; z < nz; ++z) 
            for (int j = 0; j < ny; ++j) 
                for (int i = 0; i < nx; ++i) 
                output_file << u(i, j, z)*Scale_velocity << ' ' <<
                               v(i, j, z)*Scale_velocity << ' ' << 
                               w(i, j, z)*Scale_velocity << '\n';

        output_file << "VECTORS vorticity " << getVTKType<typename ViewType::value_type>() <<  '\n';
        for (int z = 0; z < nz; ++z) 
            for (int j = 0; j < ny; ++j) 
                for (int i = 0; i < nx; ++i) 
                output_file << vorticityx(i, j, z)/Scale_time << ' ' <<
                               vorticityy(i, j, z)/Scale_time << ' ' << 
                               vorticityz(i, j, z)/Scale_time << '\n';
                               
    }
};

// Specializations of getVTKType
template<>
const char* VTKWriter::getVTKType<float>() { return "float"; }
template<>
const char* VTKWriter::getVTKType<double>() { return "double"; }
template<>
const char* VTKWriter::getVTKType<int>() { return "int"; }

#endif // VTKWRITER_H